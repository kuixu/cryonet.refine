import time, os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from CryoNetRefine.data import const
from CryoNetRefine.data.parse.restraints import ResolvedUserRestraints
from CryoNetRefine.data.write.utils import write_refined_structure_cif, write_refined_structure_cif_by_crop
from CryoNetRefine.libs.density.density import DensityInfo, mol_atom_density
from CryoNetRefine.loss.geometric import GeometricAdapter, GeometricMetricWrapper
from CryoNetRefine.loss.user_restraints import compute_user_restraint_losses

def compute_overall_cc_loss(predicted_coords, target_density, feats, atom_weights=None):
    """
    Compute overall cross-correlation loss between predicted structure and target density.
    input: predicted_coords: [batch_size, num_atoms, 3]
    input: target_density: DensityInfo
    input: feats: dict, contains atom_pad_mask and atom_resolved_mask
    input: voxel_size: float, voxel size of the target density
    output: cc_cos: float, mean cosine similarity
    output: loss_den_cos: float, mean 1-cosine similarity
    """
    batch_size, num_atoms, _ = predicted_coords.shape
    device = predicted_coords.device
    if (batch_size != 1):
        raise ValueError("batch_size must be 1")
    batch_idx = 0
    cc_cos_list = []
    loss_den_cos_list = []
    for target_density_obj in target_density:
        resolution = target_density_obj.resolution
        voxel_size = target_density_obj.voxel_size_tensor.to(device)
        current_atom_coords = predicted_coords[batch_idx]  # [num_atoms, 3]
        # unpad
        pad_masks = feats["atom_pad_mask"].squeeze(0)
        # ensure same length
        L = min(pad_masks.shape[0], current_atom_coords.shape[0])
        pad_masks = pad_masks[:L]
        current_atom_coords = current_atom_coords[:L]
        if feats.get("template_atom_present_mask", None) is not None:
          present_mask = feats["template_atom_present_mask"].reshape(-1)
          present_mask = present_mask[:L]
          atom_mask = pad_masks.bool() & present_mask.bool()
        else:
          atom_mask = pad_masks.bool()
        current_atom_coords = current_atom_coords[atom_mask]
        # atom_weight = 14.0
        atom_weight = atom_weights[atom_mask]
        mol_density, nxyz = mol_atom_density(
            current_atom_coords,
            atom_weight,
            resolution,
            voxel_size=voxel_size,
            datatype="torch"
        )
        offset = nxyz * voxel_size ## fix!!!
        mol_den = DensityInfo(
            density=mol_density,
            offset=offset,
            apix=voxel_size,
            voxel_size_tensor=voxel_size,
            datatype="torch",
            device=device
        )

        t_ov, m_ov = target_density_obj.overlap_right(mol_den)
        cc_cos = F.cosine_similarity(t_ov.reshape(1, -1), m_ov.reshape(1, -1))[0]
        loss_den_cos = 1 - cc_cos
        cc_cos_list.append(cc_cos)
        loss_den_cos_list.append(loss_den_cos)
    if len(cc_cos_list) > 0:
        cc_cos_tensor = torch.stack(cc_cos_list)
        loss_den_cos_tensor = torch.stack(loss_den_cos_list)
        return torch.mean(cc_cos_tensor), torch.mean(loss_den_cos_tensor)
    else:
        return torch.tensor(0.0, device=device), torch.tensor(1.0, device=device)


def _clash_pair_weight(x, softness, activation):
    """Map the Probe gap, in Å past the cutoff, to a per-pair clash weight.

    Both activations use the same preactivation ``-softness * x``. Sigmoid
    saturates at 1; softplus does not.
    """
    raw = -softness * x
    if activation == "softplus":
        return F.softplus(raw)
    if activation != "sigmoid":
        raise ValueError(f"Unknown clash activation: {activation}")
    return torch.sigmoid(raw)


def probe_style_clash_loss(
    predicted_coords: torch.Tensor,
    feats: dict,
    clash_cutoff: float = -0.4,  
    softness: float = 10.0,       
    exclude_neighbor_distance: int = 1,  
    eps: float = 1e-6,
    chunk_size: int = 5000,  # Chunk size for batch processing, can be adjusted based on GPU memory
    activation: str = "sigmoid",
):
    device = predicted_coords.device
    B, N, _ = predicted_coords.shape
    assert B == 1, "Expected batch size = 1"
    # Bring masks to the same device as coords, then trim invalid/padded atoms early
    atom_pad_mask = feats["atom_pad_mask"].to(device).bool()  # [1, N_pad]
    template_atom_present_mask = feats["template_atom_present_mask"].to(device).bool().squeeze()  # [N_pad] (after squeeze)

    # Align lengths defensively (some inputs may differ by a few padded positions)
    L = min(atom_pad_mask.shape[1], template_atom_present_mask.numel(), N)
    coords_full = predicted_coords[:, :L, :]  # [1, L, 3]
    atom_pad_mask_1d = atom_pad_mask.squeeze(0)[:L]  # [L]
    present_mask_1d = template_atom_present_mask.reshape(-1)[:L]  # [L]
    valid_mask_1d = atom_pad_mask_1d & present_mask_1d  # [L]
    valid_idx = torch.nonzero(valid_mask_1d, as_tuple=True)[0]  # [N_valid]

    # Optimization (big): keep only valid atoms for clash computation
    coords = coords_full[:, valid_idx, :]  # [1, N_valid, 3]
    N = coords.shape[1]
    # After trimming, all remaining atoms are valid
    atom_mask = torch.ones((1, N), dtype=torch.bool, device=device)

    # Construct vdw radii tensor according to the reference element one-hot encoding
    vdw_radii_table = torch.zeros(
        const.num_elements, dtype=torch.float32, device=device
    )
    vdw_radii_table[1:1 + len(const.vdw_radii)] = torch.tensor(
        const.vdw_radii, dtype=torch.float32, device=device
    )
    ref_element = feats["ref_element"].to(device)
    if ref_element.ndim == 3:
        # Legacy dense one-hot [1, N_pad, E]
        ref_element = ref_element.float()[:, :L, :][:, valid_idx, :]
        atom_vdw_radii = (ref_element @ vdw_radii_table.unsqueeze(-1)).squeeze(-1)  # [1, N]
    else:
        # Lightweight index representation [1, N_pad] or [N_pad]
        if ref_element.ndim == 1:
            ref_element = ref_element.unsqueeze(0)
        ref_element_idx = ref_element.long()[:, :L][:, valid_idx].clamp(0, const.num_elements - 1)
        atom_vdw_radii = vdw_radii_table[ref_element_idx]  # [1, N]

    # Mixed precision for heavy pairwise computation (reduces saved tensors memory)
    amp_enabled = device.type == "cuda"
    if amp_enabled and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    # Residue indices are chain-local. Map both residue and chain IDs through
    # the same trimmed atom-to-token indices before excluding sequence neighbors.
    atom_res_idx = atom_chain_idx = None
    token_idx = None
    if "residue_index" in feats:
        if "atom_to_token" in feats:
            att = feats["atom_to_token"].to(device)
            token_idx = att[:, :L, :].argmax(dim=-1)[:, valid_idx]
        elif "atom_token_index" in feats:
            token_idx = feats["atom_token_index"].to(device).long()[:, :L][:, valid_idx]
        if token_idx is not None:
            if "asym_id" not in feats:
                raise ValueError("asym_id is required for chain-aware clash neighbor exclusion")
            residue_index = feats["residue_index"].to(device).long()
            chain_index = feats["asym_id"].to(device).long()
            atom_res_idx = residue_index.squeeze(0).gather(0, token_idx.squeeze(0)).unsqueeze(0)
            atom_chain_idx = chain_index.squeeze(0).gather(0, token_idx.squeeze(0)).unsqueeze(0)

    # If N is large, process pairwise distances in chunks to save memory
    if N > chunk_size:
        # Batch computation to avoid allocating a [1, N, N] matrix in memory at once.
        # IMPORTANT: use gradient checkpointing per block to avoid autograd saving
        # large intermediates for every (i,j) block (which otherwise accumulates to OOM).
        soft_n_clashes = torch.tensor(0.0, device=device, requires_grad=True)
        
        def _clash_block_sum(
            coords_i: torch.Tensor,
            coords_j: torch.Tensor,
            atom_vdw_i: torch.Tensor,
            atom_vdw_j: torch.Tensor,
            diag_flag: bool,
        ) -> torch.Tensor:
            # coords_*: [1, ci/cj, 3], atom_vdw_*: [1, ci/cj]
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                diffs = coords_i.unsqueeze(2) - coords_j.unsqueeze(1)  # [1, ci, cj, 3]
                dists = torch.sqrt(torch.sum(diffs * diffs, dim=-1) + eps)  # [1, ci, cj]
                gap = dists - (atom_vdw_i.unsqueeze(2) + atom_vdw_j.unsqueeze(1))  # [1, ci, cj]
                x = gap - clash_cutoff
                prob = _clash_pair_weight(x, softness, activation)  # [1, ci, cj]
                if diag_flag:
                    # Keep strict upper triangle only (avoid self-pairs + double counting)
                    ci = coords_i.shape[1]
                    triu = torch.triu(
                        torch.ones((ci, ci), dtype=torch.bool, device=device), diagonal=1
                    )
                    prob = prob * triu.unsqueeze(0)
            return prob.sum(dtype=torch.float32)

        def _clash_block_sum_with_neighbor_exclusion(
            coords_i: torch.Tensor,
            coords_j: torch.Tensor,
            atom_vdw_i: torch.Tensor,
            atom_vdw_j: torch.Tensor,
            atom_res_i: torch.Tensor,
            atom_res_j: torch.Tensor,
            atom_chain_i: torch.Tensor,
            atom_chain_j: torch.Tensor,
            diag_flag: bool,
        ) -> torch.Tensor:
            # atom_res_*: [1, ci/cj]
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                diffs = coords_i.unsqueeze(2) - coords_j.unsqueeze(1)  # [1, ci, cj, 3]
                dists = torch.sqrt(torch.sum(diffs * diffs, dim=-1) + eps)  # [1, ci, cj]
                gap = dists - (atom_vdw_i.unsqueeze(2) + atom_vdw_j.unsqueeze(1))  # [1, ci, cj]
                x = gap - clash_cutoff
                prob = _clash_pair_weight(x, softness, activation)  # [1, ci, cj]

                # Only same-chain sequence neighbors are excluded.
                res_diff = atom_res_i.unsqueeze(2) - atom_res_j.unsqueeze(1)  # [1, ci, cj]
                same_chain = atom_chain_i.unsqueeze(2) == atom_chain_j.unsqueeze(1)
                neighbor_mask = same_chain & (torch.abs(res_diff) <= float(exclude_neighbor_distance))
                prob = prob * (~neighbor_mask).to(prob.dtype)

                if diag_flag:
                    ci = coords_i.shape[1]
                    triu = torch.triu(
                        torch.ones((ci, ci), dtype=torch.bool, device=device), diagonal=1
                    )
                    prob = prob * triu.unsqueeze(0)
            return prob.sum(dtype=torch.float32)
        
        # Process the upper triangle (since pair clashes are symmetric)
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            coords_i = coords[:, i:end_i, :]       # [1, chunk_i, 3]
            atom_mask_i = atom_mask[:, i:end_i]    # [1, chunk_i]
            atom_vdw_i = atom_vdw_radii[:, i:end_i]  # [1, chunk_i]
            
            for j in range(i, N, chunk_size):
                end_j = min(j + chunk_size, N)
                coords_j = coords[:, j:end_j, :]       # [1, chunk_j, 3]
                atom_mask_j = atom_mask[:, j:end_j]    # [1, chunk_j]
                atom_vdw_j = atom_vdw_radii[:, j:end_j]  # [1, chunk_j]

                diag_flag = i == j
                if atom_res_idx is not None:
                    atom_res_i = atom_res_idx[:, i:end_i]  # [1, chunk_i]
                    atom_res_j = atom_res_idx[:, j:end_j]  # [1, chunk_j]
                    block_loss = checkpoint(
                        _clash_block_sum_with_neighbor_exclusion,
                        coords_i,
                        coords_j,
                        atom_vdw_i,
                        atom_vdw_j,
                        atom_res_i,
                        atom_res_j,
                        atom_chain_idx[:, i:end_i],
                        atom_chain_idx[:, j:end_j],
                        diag_flag,
                        use_reentrant=False,
                    )
                else:
                    block_loss = checkpoint(
                        _clash_block_sum,
                        coords_i,
                        coords_j,
                        atom_vdw_i,
                        atom_vdw_j,
                        diag_flag,
                        use_reentrant=False,
                    )
                soft_n_clashes = soft_n_clashes + block_loss
        
        n_atoms = atom_mask.sum().clamp(min=1).float()  # Total number of valid atoms
        clashscore = soft_n_clashes * 1000.0 / n_atoms  # Clashscore normalized per 1000 atoms
        soft_n_clashes_final = soft_n_clashes
        
    else:
        # Standard computation for moderate N (single chunk, full matrix)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            diffs = coords.unsqueeze(2) - coords.unsqueeze(1)   # [1, N, N, 3]
            dists = torch.sqrt(torch.sum(diffs * diffs, dim=-1) + eps)  # [1, N, N]
        del diffs

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            r_i = atom_vdw_radii.unsqueeze(2)                        # [1, N, 1]
            r_j = atom_vdw_radii.unsqueeze(1)                        # [1, 1, N]
            r_sum = r_i + r_j                                        # [1, N, N]

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            gap = dists - r_sum  
        del dists, r_i, r_j, r_sum

        pair_mask = atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)  # [1, N, N]
        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)  # [1, N, N]
        pair_mask = pair_mask & (~eye)
        del eye

        # Use the same chain-aware exclusion as the chunked path.
        if atom_res_idx is not None:
            res_diff = atom_res_idx.unsqueeze(2) - atom_res_idx.unsqueeze(1)  # [1, N, N]
            same_chain = atom_chain_idx.unsqueeze(2) == atom_chain_idx.unsqueeze(1)
            neighbor_mask = same_chain & (torch.abs(res_diff) <= float(exclude_neighbor_distance))
            del res_diff, atom_res_idx
            pair_mask = pair_mask & (~neighbor_mask.bool())
            del neighbor_mask

        # Compute clash probabilities
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            x = gap - clash_cutoff
            clash_prob = _clash_pair_weight(x, softness, activation) * pair_mask.float()  # [1, N, N]

        # Only sum the upper triangle (to avoid double-counting)
        triu_mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device=device), diagonal=1)
        clash_prob = clash_prob * triu_mask.unsqueeze(0)
        del triu_mask, gap, pair_mask

        soft_n_clashes_final = clash_prob.sum(dim=(1, 2))  # [1]
        n_atoms = atom_mask.sum(dim=1).clamp(min=1).float()  # [1]
        clashscore = soft_n_clashes_final * 1000.0 / n_atoms       # [1]

    return clashscore, soft_n_clashes_final


def compute_geometric_losses(crop_idx, predicted_coords, feats, device, geom_root=None, top8000_path=None, data_dir=None, geometric_adapter=None, geometric_wrapper=None, weights=None, is_nucleic_acid=False, final_global_refined_coords=None, global_feats=None, use_global_clash=False, clash_activation="softplus", global_clash_evaluator=None):
    """
    Compute geometric losses via simplified wrapper.
    Returns (loss_dict)
    """
    loss_dict = {}
    time_loss_dict = {
        "build_prot": 0.0,
        "rama": 0.0,
        "rotamer": 0.0,
        "bond_angle": 0.0,
        "cbeta": 0.0,
        "ramaz": 0.0,
        "clash": 0.0,
    }
    if geometric_wrapper is None:
        wrapper = GeometricMetricWrapper(geom_root=geom_root, device=device, top8000_path=top8000_path)
    else:
        wrapper = geometric_wrapper

    data_dir_str = str(data_dir)
    record_id = feats["record"][0].id
    
    if feats.get("is_cropped", False):
        output_path = data_dir_str + f"/{record_id}_crop{crop_idx}_temp.cif"
        write_refined_structure_cif_by_crop(predicted_coords, feats, data_dir, output_path)
        # output_path = data_dir_str + f"/{record_id}_crop{crop_idx}_temp.pdb"
        # write_refined_structure_pdb_by_crop(predicted_coords, feats, data_dir, output_path)
    else:
        output_path = data_dir_str + f"/{record_id}_temp.cif"
        write_refined_structure_cif(feats, predicted_coords, data_dir, output_path)
        # write_refined_structure_pdb(predicted_coords, feats, data_dir, output_path)
    if not is_nucleic_acid:
        if geometric_adapter is None:
            adapter = GeometricAdapter(device=str(device),data_dir=data_dir)
        else:
            adapter = geometric_adapter
        coords_geo, seq_idx, res_mask, atom_mask_geo = adapter.convert(predicted_coords, feats)
        loss_dict , time_loss_dict = wrapper.compute(crop_idx, coords_geo, seq_idx,  atom_mask_geo, weights, output_path)

    bonded_geometry_enabled = bool(weights.get("bond", 0.0) or weights.get("angle", 0.0) > 0.0)
    planarity_enabled = weights.get("planarity", 0.0) > 0.0
    nonbonded_enabled = weights.get("nonbonded", 0.0) > 0.0
    # Keep nonbonded independently switchable, including when bond and angle are disabled.
    if bonded_geometry_enabled or nonbonded_enabled or planarity_enabled:
        bond_angle_start_time = time.time()

        model_coord = predicted_coords[0]  # Take first model
        pad_masks = feats["atom_pad_mask"].squeeze(0)
        present_mask = feats['template_atom_present_mask'].squeeze((0, 1))
        pred_coords_unpad_tensor = model_coord[pad_masks.bool() & present_mask.bool()]
        #skip atom_is not present
        crop_key = f"{crop_idx}"
        if not is_nucleic_acid:
            gm = wrapper._crop_cache[crop_key]
        else:
            gm = wrapper.GeoMetric 
        cache_key = f"{record_id}_crop{crop_idx}"

        geometry_options = {"include_planarity": True} if planarity_enabled else {}
        result = gm.compute_bond_angle_rmsd_from_pdb(
            output_path, pred_coords_unpad_tensor, cache_key=cache_key, **geometry_options
        )
        if bonded_geometry_enabled or nonbonded_enabled:
            loss_dict["nonbonded"] = result["nonbonded_loss"]
        if weights.get("bond", 0.0) > 0.0:
            loss_dict["bond"] = result["bond_rmsd"]
        if weights.get("angle", 0.0) > 0.0:
            loss_dict["angle"] = result["angle_rmsd"]
        if planarity_enabled:
            loss_dict["planarity"] = result["planarity_loss"]
        bond_angle_end_time = time.time()
        time_loss_dict["bond_angle"] = bond_angle_end_time - bond_angle_start_time
    else:
        loss_dict["bond"] = torch.tensor(0.0, device=device)
        loss_dict["angle"] = torch.tensor(0.0, device=device)
        time_loss_dict["bond_angle"] = 0.0


    if weights.get("clash", 0.0) > 0.0:
        clash_start_time = time.time()
        if use_global_clash:
            clashscore, _ = (global_clash_evaluator or probe_style_clash_loss)(
                final_global_refined_coords,  # [B, N, 3]
                global_feats,
                clash_cutoff=-0.4,
                softness=10.0,
                activation=clash_activation,
            )
        else:
            clashscore, _ = probe_style_clash_loss(
                predicted_coords,  # [B, N, 3]
                feats,
                clash_cutoff=-0.4,
                softness=10.0,
                activation=clash_activation,
            )
        loss_dict["clash"] = clashscore.mean()
        time_loss_dict["clash"] = time.time() - clash_start_time
        
    else:
        loss_dict["clash"] = torch.zeros((), device=device)
        time_loss_dict["clash"] = 0.0

    try:
        os.remove(output_path)
    except FileNotFoundError:
        pass
    return loss_dict, time_loss_dict

def refine_loss(
    crop_idx,
    predicted_coords,
    target_density,
    feats,
    args,
    geometric_adapter=None,
    geometric_wrapper=None,
    atom_weights=None,
    final_global_refined_coords=None,
    global_feats=None,
    use_global_clash=None,
    user_restraints: ResolvedUserRestraints | None = None,
    global_clash_evaluator=None,
):
    device = predicted_coords.device
    weights = args.weight_dict

    total_loss = torch.zeros((), device=device, dtype=predicted_coords.dtype)
    loss_dict = {}
    time_loss_dict = {}
    cc_value = torch.tensor(0.0, device=device, dtype=predicted_coords.dtype)

    # Density CC loss
    start_time = time.time()

    den_w = float(weights.get("den", 0.0))
    if den_w > 0.0 and target_density is not None:
        cc_value, cc_loss = compute_overall_cc_loss(
            predicted_coords, target_density, feats,
            atom_weights=atom_weights
        )

        total_loss = total_loss + den_w * cc_loss
        loss_dict["CC"] = cc_value
        loss_dict["cc_loss"] = cc_loss * den_w
        CC_time = time.time() - start_time
    else:
        cc_loss = torch.tensor(0.0, device=device, dtype=predicted_coords.dtype)
        cc_value = torch.tensor(0.0, device=device, dtype=predicted_coords.dtype)
        loss_dict["CC"] = cc_value
        loss_dict["cc_loss"] = cc_loss * den_w
        CC_time = time.time() - start_time
    
    geo_w = float(weights.get("geometric", 0.0))
    if use_global_clash is None:
        use_global_clash = args.use_global_clash
    
    # Check if this is a nucleic acid sequence - skip geometric losses for DNA/RNA
    # feats is a dict (crop_batch), so use dict access
    sequence_type = feats.get('molecule_type', 'PROTEIN')
    is_nucleic_acid = sequence_type in ['DNA', 'RNA', 'NONPOLYMER']
    
    # if geo_w > 0.0 and not is_nucleic_acid:
    if geo_w > 0.0:
        # Geometric losses (only for protein sequences)
        geo_losses, time_loss_dict = compute_geometric_losses(
            crop_idx,
            predicted_coords,
            feats,
            device,
            geom_root=getattr(args, "geo_metric_root", None),
            data_dir=getattr(args, "data_dir", None),
            geometric_adapter=geometric_adapter,
            geometric_wrapper=geometric_wrapper,
            weights=weights,
            is_nucleic_acid=is_nucleic_acid,
            final_global_refined_coords=final_global_refined_coords,
            global_feats=global_feats,
            use_global_clash=use_global_clash,
            clash_activation=getattr(args, "clash_activation", "softplus"),
            global_clash_evaluator=global_clash_evaluator,
        )
        # Expose each component with weights
        for name, value in geo_losses.items():
            loss_dict[f"{name}"] = value * weights.get(name, 0.0)

        # Combine with weights (allow per-term weights, fallback to global 'geometric')
        geom_weight = float(weights.get("geometric", 0.0))
        rama_w = float(weights.get("rama", geom_weight))
        rotamer_w = float(weights.get("rotamer", geom_weight))
        cbeta_w = float(weights.get("cbeta", geom_weight))
        bond_w = float(weights.get("bond", geom_weight))
        angle_w = float(weights.get("angle", geom_weight))
        planarity_w = float(weights.get("planarity", 0.0))
        ramaz_w = float(weights.get("ramaz", geom_weight))
        nonbonded_w = float(weights.get("nonbonded", geom_weight))
        clash_w = float(weights.get("clash", geom_weight))

        if predicted_coords.device.type == "npu":
            # Preserve the float64 CPU geometry scalars; copies remain
            # differentiable back to the NPU network.
            total_loss = total_loss.cpu()
            geo_losses = {name: value.cpu() for name, value in geo_losses.items()}

        total_loss = (
            total_loss
            + rama_w * geo_losses.get("rama", torch.zeros((), device=total_loss.device))
            + rotamer_w * geo_losses.get("rotamer", torch.zeros((), device=total_loss.device))
            + cbeta_w * geo_losses.get("cbeta", torch.zeros((), device=total_loss.device))
            + bond_w * geo_losses.get("bond", torch.zeros((), device=total_loss.device))
            + angle_w * geo_losses.get("angle", torch.zeros((), device=total_loss.device))
            + planarity_w * geo_losses.get("planarity", torch.zeros((), device=total_loss.device))
            + ramaz_w * geo_losses.get("ramaz", torch.zeros((), device=total_loss.device))
            + nonbonded_w * geo_losses.get("nonbonded", torch.zeros((), device=total_loss.device))
            + clash_w * geo_losses.get("clash", torch.zeros((), device=total_loss.device))
        )
    if is_nucleic_acid:
        # For nucleic acid sequences, skip geometric losses but still populate loss_dict with zeros
        loss_dict["rama"] = torch.zeros((), device=device)
        loss_dict["rotamer"] = torch.zeros((), device=device)
        loss_dict["cbeta"] = torch.zeros((), device=device)
        loss_dict["ramaz"] = torch.zeros((), device=device)
        time_loss_dict["build_prot"] = 0.0
        time_loss_dict["rama"] = 0.0
        time_loss_dict["rotamer"] = 0.0
        time_loss_dict["cbeta"] = 0.0
        time_loss_dict["ramaz"] = 0.0

    restraint_coords = None
    if final_global_refined_coords is not None:
        restraint_coords = final_global_refined_coords
    elif predicted_coords is not None:
        restraint_coords = predicted_coords
    user_losses = compute_user_restraint_losses(restraint_coords, user_restraints)
    if predicted_coords.device.type == "npu":
        total_loss = total_loss.cpu()
        user_losses = {name: value.cpu() for name, value in user_losses.items()}
    user_bond_w = float(weights.get("user_bond", 0.0))
    user_angle_w = float(weights.get("user_angle", 0.0))
    user_plane_parallelity_w = float(weights.get("user_plane_parallelity", 0.0))
    loss_dict["user_bond"] = user_losses["user_bond"] * user_bond_w
    loss_dict["user_angle"] = user_losses["user_angle"] * user_angle_w
    loss_dict["user_plane_parallelity"] = user_losses["user_plane_parallelity"] * user_plane_parallelity_w
    total_loss = (
        total_loss
        + user_bond_w * user_losses["user_bond"]
        + user_angle_w * user_losses["user_angle"]
        + user_plane_parallelity_w * user_losses["user_plane_parallelity"]
    )
    
    time_loss_dict["CC_time"] = CC_time
    time_loss_dict["total_loss_time"] = time.time() - start_time
    return cc_value, total_loss, loss_dict, time_loss_dict
