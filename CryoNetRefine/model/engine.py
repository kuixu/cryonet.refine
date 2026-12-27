#!/usr/bin/env python3
"""
CryoNet.Refine Refinement Script

This script performs structure refinement using density-guided diffusion.
It freezes all modules except the diffusion module and uses CC loss for optimization.
"""

import random,time, os
from pathlib import Path
import pickle
import gc
from functools import partial
import numpy as np
import torch
from CryoNetRefine.accelerator import device_api
from CryoNetRefine.model.crop_store import file_backed
from CryoNetRefine.data.feature.featurizer import BoltzFeaturizer
from CryoNetRefine.data.const import atom_weight, atomic_to_symbol
from CryoNetRefine.data.parse.restraints import ResolvedUserRestraints
from CryoNetRefine.data.parse.input import RefineArgs
from CryoNetRefine.data.write.utils import write_refined_structure
from CryoNetRefine.data.crop.molecule_aware import MoleculeTypeAwareSlidingWindowCropper
from CryoNetRefine.model.model import CryoNetRefineModel
from CryoNetRefine.loss.geometric import GeometricMetricWrapper, GeometricAdapter
from CryoNetRefine.loss.loss import refine_loss, probe_style_clash_loss
from CryoNetRefine.loss.incremental_clash import IncrementalClash
from CryoNetRefine.loss.spatial_clash import SpatialClash


def _detach_metric_dict(metric_dict):
    detached = {}
    for key, value in metric_dict.items():
        if isinstance(value, torch.Tensor):
            detached[key] = float(value.detach().cpu().item())
        else:
            detached[key] = float(value)
    return detached


def _crop_feature_token_limit(max_tokens: int, actual_tokens: int):
    """Choose featurizer padding while preserving max_tokens as a crop limit."""
    configured = os.environ.get(
        "CRYONET_REFINE_DYNAMIC_TOKEN_PADDING", ""
    ).strip().lower()
    if configured in ("", "0", "false", "no", "off"):
        return max_tokens if max_tokens > 0 else None
    if configured not in ("1", "true", "yes", "on"):
        raise ValueError(
            "CRYONET_REFINE_DYNAMIC_TOKEN_PADDING must be a boolean value"
        )
    return actual_tokens


def set_seed(seed, device=None):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # torch seed init.
    torch.manual_seed(seed)
    if device is not None and torch.device(device).type == 'npu':
        torch.npu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = True # train speed is slower after set False 
    # https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    # avoiding nondeterministic algorithms (see https://pytorch.org/docs/stable/notes/randomness.html)
    torch.use_deterministic_algorithms(True)


class Engine:
    """CryoNet.Refine structure refinement class."""
    def __init__(
        self,
        model: CryoNetRefineModel,
        refine_args: RefineArgs,
        model_args: dict,
        device: str = "cuda",
        target_density=None,
        max_tokens: int = 1024,
        enable_cropping: bool = True,
        pdb_id: str = None, 
        gpu_count: int = 1,
    ):
        self.model = model
        self.refine_args = refine_args
        self.model_args = model_args
        self.device = device
        self.accelerator = device_api(device)
        self.target_density = target_density
        self.max_tokens = max_tokens
        self.enable_cropping = enable_cropping
        self.pdb_id = pdb_id
        self.gpu_count = int(gpu_count)
        self._multi_gpu_runner = None
        if self.gpu_count < 1:
            raise ValueError("gpu_count must be positive")
        if self.gpu_count > 1:
            if self.accelerator is None or self.gpu_count > self.accelerator.device_count():
                raise ValueError("Requested accelerator count exceeds the visible devices")
        self.final_global_refined_coords = None
        self.global_feats = None
        self.crop_first_tokenized = None
        self.crop_first_molecules = None
        self.crop_first_record = None
        self.crop_first_plans = None
        self.crop_first_featurizer = None
        self.crop_first_override_method = None
        self.crop_first_seed = 42
        self.crop_batch_cache = {}
        self.crop_feature_cache = {}
        self.global_template_coords_cache = None
        self._use_global_clash_this_run = self.refine_args.use_global_clash
        self.user_restraints: ResolvedUserRestraints | None = None
        self.global_atom_lookup: dict[int, str] | None = None
        # Initialize cropper if needed
        if self.enable_cropping:
            if self.refine_args.use_molecule_aware_cropping:
                self.molecule_aware_cropper = MoleculeTypeAwareSlidingWindowCropper(
                    crop_size=self.max_tokens,
                    overlap_size=0,  
                    min_crop_size=self.max_tokens
                )
                self.cropper = None
                self.sequence_cropper = None
                # print(f"Molecule-aware cropping enabled: max_tokens={self.max_tokens}")
            else:
                raise ValueError("No cropping method selected")
        else:
            self.cropper = None
            self.sequence_cropper = None
            self.molecule_aware_cropper = None
            print("🔧 Cropping disabled")
        self.geometric_adapter = GeometricAdapter(
            device=device,
            data_dir=refine_args.data_dir
        )
        self.geometric_wrapper = GeometricMetricWrapper(
            geom_root=getattr(refine_args, "geo_metric_root", None),
            pdb_id=pdb_id,
            device=device
        )
        # Freeze all parameters except diffusion module
        self._freeze_modules()
        # Setup optimizer for diffusion module only
        self._setup_optimizer()
        # Setup loss tracking
        self.loss_history = []
        self.best_loss = float('inf')
        self.patience_counter = 0
        # Initialize crop initial CC storage
        self.crop_initial_cc = {}
        if hasattr(self.model, "structure_module") and hasattr(self.model.structure_module, "score_model"):
            sm = self.model.structure_module.score_model
            sm.activation_checkpointing = False
            if hasattr(sm, "token_transformer"):
                sm.token_transformer.activation_checkpointing = False
            if hasattr(sm, "atom_attention_encoder"):
                sm.atom_attention_encoder.activation_checkpointing = False
            if hasattr(sm, "atom_attention_decoder"):
                sm.atom_attention_decoder.activation_checkpointing = False

    def set_user_restraints(self, restraints: ResolvedUserRestraints | None) -> None:
        self.user_restraints = restraints
        self.global_atom_lookup = None if restraints is None else restraints.atom_lookup
    def _get_model(self):
        """Get the actual model, handling DDP wrapping."""
        if hasattr(self.model, 'module'):
            # Model is wrapped with DDP
            return self.model.module
        return self.model
    def _freeze_modules(self):
        """Freeze all modules except the diffusion module."""
        # print("Freezing modules except diffusion module...")
        model = self._get_model()
        
        # Freeze all parameters first
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze only diffusion module parameters
        diffusion_params = 0
        unfrozen_paras = ['structure_module']
        for name, param in model.named_parameters():
            for unfrozen_para in unfrozen_paras:
                if unfrozen_para in name:
                    param.requires_grad = True
                    diffusion_params += param.numel()
        # print(f"Unfrozen diffusion module parameters: {diffusion_params:,}")
        # Verify that we have trainable parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters found! Check if structure_module exists.")
        # print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
        
    def _setup_optimizer(self):
        """Setup optimizer for diffusion module parameters only."""
        model = self._get_model()
        
        # Get trainable parameters (only diffusion module)
        trainable_params = [
            param for param in model.parameters() 
            if param.requires_grad
        ]
        if not trainable_params:
            raise ValueError("No trainable parameters found!")
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.refine_args.learning_rate,
            weight_decay=0
        )
        # print(f"Setup optimizer with {len(trainable_params)} parameter groups")


    def should_use_cropping(self, batch):
        """Check if cropping should be used for this batch."""
        if not self.enable_cropping:
            return False
        if self.refine_args.use_molecule_aware_cropping and self.molecule_aware_cropper is not None:
            return True
        if self.refine_args.use_sequence_cropping and self.sequence_cropper is not None:
            return True
        if self.cropper is not None:
            return True
        return False

    def set_crop_first_context(
        self,
        tokenized,
        molecules,
        record,
        crop_plans,
        override_method=None,
        random_seed: int = 42,
        featurizer: BoltzFeaturizer | None = None,
    ) -> None:
        """Attach crop-first inputs so crops are featurized on demand."""
        if getattr(self, "_multi_gpu_runner", None) is not None:
            self._multi_gpu_runner.close()
            self._multi_gpu_runner = None
        self.crop_first_tokenized = tokenized
        self.crop_first_molecules = molecules
        self.crop_first_record = record
        self.crop_first_plans = list(crop_plans)
        self.crop_first_override_method = override_method
        self.crop_first_seed = int(random_seed)
        self.crop_first_featurizer = featurizer if featurizer is not None else BoltzFeaturizer()
        # Cache keys are crop-local, so caches must never survive a record change.
        self.crop_batch_cache.clear()
        self.crop_feature_cache.clear()
        self.global_template_coords_cache = None
        if hasattr(self, "crop_atom_types_cache"):
            self.crop_atom_types_cache.clear()

    def _get_crop_first_batch(self, batch, crop_info):
        """Build a deterministic crop batch once and reuse its CPU tensors."""
        crop_idx, crop_token_indices, molecule_type, crop_metadata = self._unpack_crop_info(crop_info)
        cached = self.crop_batch_cache.get(crop_idx)
        if cached is not None:
            return dict(cached["batch"]), cached["atom_mask"], cached["token_indices"]

        if isinstance(crop_token_indices, torch.Tensor):
            crop_token_indices_np = crop_token_indices.detach().cpu().numpy()
        else:
            crop_token_indices_np = np.asarray(crop_token_indices, dtype=np.int64)
        random_state = np.random.default_rng(self.crop_first_seed + crop_idx)
        features, global_token_indices, global_atom_indices = self.crop_first_featurizer.process_crop(
            data=self.crop_first_tokenized,
            crop_token_indices=crop_token_indices_np,
            random=random_state,
            molecules=self.crop_first_molecules,
            max_atoms=None,
            max_tokens=_crop_feature_token_limit(
                self.max_tokens, len(crop_token_indices_np)
            ),
            compute_frames=True,
            override_method=self.crop_first_override_method,
        )
        crop_batch = self._single_sample_to_batch(features)
        crop_batch["record"] = [self.crop_first_record]
        crop_batch["is_cropped"] = True
        crop_batch["crop_type"] = "molecule_aware"
        crop_batch["molecule_type"] = molecule_type
        crop_batch["crop_metadata"] = crop_metadata
        crop_batch["crop_idx"] = crop_idx
        crop_batch["crop_size"] = int(len(global_token_indices))
        crop_batch["crop_start"] = int(global_token_indices.min()) if len(global_token_indices) else 0
        crop_batch["global_atom_indices"] = torch.from_numpy(
            np.asarray(global_atom_indices, dtype=np.int64)
        ).long()

        n_global_atoms = int(batch["atom_pad_mask"].shape[1])
        crop_atom_mask = torch.zeros(n_global_atoms, dtype=torch.bool)
        crop_atom_mask[crop_batch["global_atom_indices"]] = True
        cached = {
            "batch": crop_batch,
            "atom_mask": crop_atom_mask,
            "token_indices": global_token_indices,
        }
        self.crop_batch_cache[crop_idx] = file_backed(cached, f"batch {crop_idx}")
        return dict(crop_batch), crop_atom_mask, global_token_indices

    def _unpack_crop_info(self, crop_info):
        """Return (crop_idx, crop_token_indices, molecule_type, crop_metadata)."""
        if hasattr(crop_info, "crop_idx"):
            return (
                int(crop_info.crop_idx),
                crop_info.global_token_indices,
                crop_info.molecule_type,
                crop_info.metadata,
            )
        return crop_info

    def _single_sample_to_batch(self, features: dict) -> dict:
        """Add batch dim to per-sample feature dict (batch_size=1)."""
        batched = {}
        keep_unbatched = {"token_to_backbone_atoms", "token_backbone_mask"}
        for key, value in features.items():
            if isinstance(value, torch.Tensor) and key not in keep_unbatched:
                batched[key] = value.unsqueeze(0)
            else:
                batched[key] = value
        return batched


    def refine_step_with_molecule_aware_cropping(self, batch, target_density=None, iteration=0, data_dir=None, out_dir=None):
        """Perform one refinement step with molecule-type-aware cropping."""
        
        # Use pre-computed crop metadata (lightweight) instead of recomputing.
        if hasattr(self, 'cached_crop_info') and self.cached_crop_info is not None:
            all_crops = self.cached_crop_info
            num_crops = len(all_crops)
        else:
            # Fallback: compute crop indices on the fly.
            all_crops = self.molecule_aware_cropper.get_molecule_type_aware_crops(batch)
            num_crops = len(all_crops)
            print("⚠️  Warning: Using on-the-fly crop computation (cache not available)")
        
        self.optimizer.zero_grad(set_to_none=True)
        total_loss_value = 0.0
        
        # Process each molecule-aware crop sequentially. Keep static crop inputs
        # and the aggregate coordinates on GPU across recycles.
        if self.global_template_coords_cache is None:
            self.global_template_coords_cache = (
                batch["template_coords"].squeeze(0).to(self.device).detach()
            )
        refined_coords = torch.zeros_like(self.global_template_coords_cache)
        self.final_global_refined_coords = self.global_template_coords_cache.clone()
        # A new recycle resets the coordinates, so never reuse its pair sum.
        clash_type = (SpatialClash if os.environ.get("CRYONET_REFINE_SPATIAL_CLASH", "0") == "1"
                      else IncrementalClash)
        self.incremental_clash = (
            clash_type(probe_style_clash_loss)
            if os.environ.get("CRYONET_REFINE_INCREMENTAL_CLASH", "1") == "1"
            else None
        )

        loss_dict_list = []
        time_loss_dict_list = []

        # Build the first recycle's caches in the original RNG and crop order.
        # Warm prediction can then run concurrently without changing featurization.
        if getattr(self, "gpu_count", 1) > 1 and iteration > 0:
            from CryoNetRefine.model.multi_gpu import MultiGPUCrops
            if self._multi_gpu_runner is None:
                self._multi_gpu_runner = MultiGPUCrops(self, self.gpu_count, target_density)
            try:
                return self._multi_gpu_runner.step(
                    batch, all_crops, target_density, iteration, data_dir, out_dir
                )
            except BaseException:
                self._multi_gpu_runner.close()
                self._multi_gpu_runner = None
                self.optimizer.zero_grad(set_to_none=True)
                raise
        
        # GPU mem
        for crop_idx, crop_info in enumerate(all_crops):
            crop_idx_info, crop_token_indices, molecule_type, crop_metadata = self._unpack_crop_info(crop_info)
            if self.crop_first_tokenized is not None and self.crop_first_molecules is not None:
                crop_batch, crop_atom_mask, crop_token_indices = self._get_crop_first_batch(
                    batch, crop_info
                )
            else:
                crop_batch, crop_token_indices, crop_atom_mask = self.molecule_aware_cropper.extract_molecule_aware_crop_from_batch(
                    batch, crop_info
                )
            crop_batch = {
                k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in crop_batch.items()
            }
            crop_atom_mask = crop_atom_mask.to(self.device)
            
            # Run refinement step on crop
            crop_loss, crop_predicted_coords, loss_dict, time_loss_dict = self.refine_step_single_crop(
                crop_batch, target_density, iteration, data_dir, out_dir, int(crop_idx_info), crop_atom_mask
            )
            loss_dict_cpu = _detach_metric_dict(loss_dict)
            time_loss_dict_cpu = _detach_metric_dict(time_loss_dict)
            crop_loss_scaled = crop_loss / num_crops
            
            # Update refined_coords
            refined_coords[crop_atom_mask.unsqueeze(0)] = (
                crop_predicted_coords[crop_batch['atom_pad_mask']]
                .detach()
            )
            
            # Accumulate loss (average across crops)
            total_loss_value += float(crop_loss_scaled.detach().cpu().item())
            # Backward pass
            crop_loss_scaled.backward(retain_graph=False)
            # Clean up
            del crop_loss_scaled, crop_loss, crop_predicted_coords, crop_batch
            del crop_token_indices, crop_atom_mask, loss_dict, time_loss_dict
            
            loss_dict_list.append(loss_dict_cpu)
            time_loss_dict_list.append(time_loss_dict_cpu)
        
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        # if out_dir:
        #     output_path = out_dir / "refined_predictions" / f"{self.pdb_id}" /f"{self.pdb_id}_iteration_{iteration:04d}_refined_structure.cif"
        #     write_refined_structure(batch, refined_coords, data_dir, output_path)
        return {
            "total_loss": total_loss_value,
            "loss_dic_list": loss_dict_list,
            "time_loss_dict_list": time_loss_dict_list,
            "predicted_coords": refined_coords
        }

    def clear_caches(self):
        if hasattr(self, 'geometric_adapter'):
            self.geometric_adapter.clear_cache()
        if hasattr(self, 'geometric_wrapper'):
            self.geometric_wrapper.clear_cache()
        
        # Clear atom types cache
        if hasattr(self, 'crop_atom_types_cache'):
            self.crop_atom_types_cache.clear()
        
        if self.accelerator is not None:
            self.accelerator.empty_cache()
        gc.collect()
    
    def get_atom_types(self, crop_batch):
        """
        Extract atom types from crop_batch.
        
        Args:
            crop_batch: Dictionary containing batch data with 'ref_element' field
            
        Returns:
            torch.Tensor: Atom element indices [N_atoms] where each value is the atomic number
        """
        if 'ref_element' not in crop_batch:
            print("⚠️  Warning: 'ref_element' not found in crop_batch")
            return None
            
        # ref_element is one-hot encoded with shape [B, N_atoms, 128]
        ref_element = crop_batch['ref_element']  # [B, N_atoms, 128]
        
        # Convert one-hot to indices (atomic numbers)
        # The one-hot encoding represents atomic numbers, where index 0 = atomic number 0, etc.
        atom_types = torch.argmax(ref_element, dim=-1)  # [B, N_atoms]
        
        # Remove batch dimension if present
        if atom_types.shape[0] == 1:
            atom_types = atom_types.squeeze(0)  # [N_atoms]
            
        return atom_types
    
    def get_atom_type_symbols(self, crop_batch):
        """
        Extract atom type symbols from crop_batch.
        
        Args:
            crop_batch: Dictionary containing batch data with 'ref_element' field
            
        Returns:
            list: List of atom element symbols (e.g., ['C', 'N', 'O', 'S'])
        """
        atom_types = self.get_atom_types(crop_batch)
        if atom_types is None:
            return None
            
        # Convert atomic numbers to element symbols
        # Common elements mapping (atomic number -> symbol)
        element_symbols = {
            0: 'X',   # Unknown/placeholder
            1: 'H',   # Hydrogen
            6: 'C',   # Carbon
            7: 'N',   # Nitrogen
            8: 'O',   # Oxygen
            15: 'P',  # Phosphorus
            16: 'S',  # Sulfur
            9: 'F',   # Fluorine
            17: 'Cl', # Chlorine
            35: 'Br', # Bromine
            53: 'I',  # Iodine
        }
        
        # Convert to list and map to symbols
        atom_type_list = atom_types.tolist()
        atom_symbols = [element_symbols.get(atomic_num, f'X{atomic_num}') for atomic_num in atom_type_list]
        
        return atom_symbols
    
    def get_cached_atom_types(self, cache_key):
        """
        Get cached atom types for a specific crop.
        
        Args:
            cache_key: Cache key for the crop
            
        Returns:
            tuple: (atom_types, atom_symbols) or (None, None) if not cached
        """
        if hasattr(self, 'crop_atom_types_cache') and cache_key in self.crop_atom_types_cache:
            cached_data = self.crop_atom_types_cache[cache_key]
            return cached_data['atom_types'], cached_data['atom_symbols']
        return None, None
    
    def get_atom_radius_weights(self, atom_types):
        """
        Get atom radius weights based on atom types.
        
        Args:
            atom_types: torch.Tensor of atomic numbers [N_atoms]
            
        Returns:
            torch.Tensor: Atom radius weights [N_atoms], default weight is 1.0
        """
        if atom_types is None:
            return None
            
        weights = torch.ones_like(atom_types, dtype=torch.float32)

        
        for atomic_num, symbol in atomic_to_symbol.items():
            if symbol in atom_weight:
                mask = (atom_types == atomic_num)
                weights[mask] = atom_weight[symbol]
        
        return weights 
    
    def get_cached_atom_radius_weights(self, cache_key):
        """
        Get cached atom radius weights for a specific crop.
        
        Args:
            cache_key: Cache key for the crop
            
        Returns:
            torch.Tensor: Atom radius weights [N_atoms] or None if not cached
        """
        if hasattr(self, 'crop_atom_types_cache') and cache_key in self.crop_atom_types_cache:
            return self.crop_atom_types_cache[cache_key]['atom_radius_weights']
        return None

    def _move_diffusion_conditioning_to_device(self, diffusion_conditioning, device):
        """Helper function to move diffusion_conditioning to device, handling to_keys partial function."""
        result = {}
        for k, v in diffusion_conditioning.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(device)
            elif isinstance(v, partial) and k == 'to_keys':
                # Handle to_keys partial function: extract indexing_matrix and move to device
                if 'indexing_matrix' in v.keywords:
                    indexing_matrix = v.keywords['indexing_matrix'].to(device)
                    # Recreate the partial function with updated indexing_matrix
                    result[k] = partial(
                        v.func,
                        indexing_matrix=indexing_matrix,
                        W=v.keywords.get('W'),
                        H=v.keywords.get('H')
                    )
                else:
                    result[k] = v
            else:
                result[k] = v
        return result
    
    def _move_diffusion_conditioning_to_cpu(self, diffusion_conditioning):
        """Helper function to move diffusion_conditioning to CPU, handling to_keys partial function."""
        result = {}
        for k, v in diffusion_conditioning.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.detach().cpu()
            elif isinstance(v, partial) and k == 'to_keys':
                # Handle to_keys partial function: extract indexing_matrix and move to CPU
                if 'indexing_matrix' in v.keywords:
                    indexing_matrix = v.keywords['indexing_matrix'].detach().cpu()
                    # Recreate the partial function with updated indexing_matrix
                    result[k] = partial(
                        v.func,
                        indexing_matrix=indexing_matrix,
                        W=v.keywords.get('W'),
                        H=v.keywords.get('H')
                    )
                else:
                    result[k] = v
            else:
                result[k] = v
        return result

    def _cache_static_crop_features(self, s, z, diffusion_conditioning, s_inputs):
        """Store exact static crop features in host memory between recycles."""
        cached_z = (
            None
            if diffusion_conditioning.get("token_trans_z") is not None
            else z.detach().cpu()
        )
        return {
            "s": s.detach().cpu(),
            "z": cached_z,
            "diffusion_conditioning": self._move_diffusion_conditioning_to_cpu(
                diffusion_conditioning
            ),
            "s_inputs": s_inputs.detach().cpu(),
        }

    def _load_static_crop_features(self, cached_features):
        """Load one crop's static features without changing dtype or values."""
        cached_z = cached_features["z"]
        return (
            cached_features["s"].to(self.device),
            None if cached_z is None else cached_z.to(self.device),
            self._move_diffusion_conditioning_to_device(
                cached_features["diffusion_conditioning"], self.device
            ),
            cached_features["s_inputs"].to(self.device),
        )

    def refine_step_single_crop(self, crop_batch, target_density=None, iteration=0, data_dir=None, out_dir=None, crop_idx=0, crop_atom_mask=None):
        """Perform refinement on a single crop."""
        predicted_coords, atom_radius_weights, start_time = self.predict_single_crop(
            crop_batch, target_density, iteration, crop_idx
        )
        return self.score_single_crop(
            predicted_coords, atom_radius_weights, crop_batch, target_density,
            iteration, data_dir, out_dir, crop_idx, crop_atom_mask, start_time
        )

    def predict_single_crop(self, crop_batch, target_density=None, iteration=0, crop_idx=0):
        """Predict coordinates without touching the ordered global assembly."""
        start_time = time.time()
        # Move only this crop's tensors to the target device.
        # This avoids putting the whole batch on GPU at once.
       

        initial_coords = crop_batch["template_coords"]
        # Create cache key early for atom types caching
        cache_mode = "cropfirst_v1" if self.crop_first_tokenized is not None else "legacy"
        cache_key = (
            f"{cache_mode}_crop_{crop_idx}_"
            f"tokens_{crop_batch['token_pad_mask'].shape[1]}_"
            f"atoms_{crop_batch['atom_pad_mask'].shape[1]}"
        )
        
        if iteration == 0:
            atom_types = self.get_atom_types(crop_batch)
            atom_symbols = self.get_atom_type_symbols(crop_batch)
            if atom_types is not None and atom_symbols is not None:
                # Print some examples
                num_atoms = min(10, atom_types.shape[0])
                
                # Count atom types
                unique_types, counts = torch.unique(atom_types, return_counts=True)
                # print(f"    Atom type distribution:")
                for atomic_num, count in zip(unique_types.tolist(), counts.tolist()):
                    symbol = atom_symbols[atom_types.tolist().index(atomic_num)] if atomic_num in atom_types.tolist() else f'X{atomic_num}'
                    # print(f"      {symbol} (atomic_num={atomic_num}): {count} atoms")
                
                # Get atom radius weights
                atom_radius_weights = self.get_atom_radius_weights(atom_types)
                
                # Cache atom types and weights for this crop
                if not hasattr(self, 'crop_atom_types_cache'):
                    self.crop_atom_types_cache = {}
                self.crop_atom_types_cache[cache_key] = {
                    'atom_types': atom_types.detach().cpu(),
                    'atom_symbols': atom_symbols,
                    'atom_radius_weights': atom_radius_weights.detach().cpu()
                }

        else:
            # Use cached atom types for subsequent recycles
            if hasattr(self, 'crop_atom_types_cache') and cache_key in self.crop_atom_types_cache:
                atom_types = self.crop_atom_types_cache[cache_key]['atom_types'].to(self.device)
                atom_symbols = self.crop_atom_types_cache[cache_key]['atom_symbols']
                atom_radius_weights = self.crop_atom_types_cache[cache_key]['atom_radius_weights'].to(self.device)
            else:
                # Fallback: compute atom types if cache miss
                atom_types = self.get_atom_types(crop_batch)
                atom_symbols = self.get_atom_type_symbols(crop_batch)
                atom_radius_weights = self.get_atom_radius_weights(atom_types)
        if not crop_batch["template_coords"].requires_grad:
            crop_batch["template_coords"] = crop_batch["template_coords"].clone().requires_grad_(True)
        
        # Ensure initial_coords has the correct shape [B, N, 3]
        if len(initial_coords.shape) == 4:  # [B, 1, N, 3] -> [B, N, 3]
            initial_coords = initial_coords.squeeze(1)
        
        if cache_key in self.crop_feature_cache and iteration > 0:
            cached_features = self.crop_feature_cache[cache_key]
            s, z, diffusion_conditioning, s_inputs = self._load_static_crop_features(
                cached_features
            )
        else:
            # Get actual model (handles DDP wrapping)
            model = self._get_model()
            with torch.no_grad():
                model.eval()  # Ensure trunk is in eval mode
                s_inputs = model.input_embedder(crop_batch)
                s_init = model.s_init(s_inputs)
                
                z_init = (
                    model.z_init_1(s_inputs)[:, :, None]
                    + model.z_init_2(s_inputs)[:, None, :]
                )
                relative_position_encoding = model.rel_pos(crop_batch)
                z_init = z_init + relative_position_encoding
                z_init = z_init + model.token_bonds(crop_batch["token_bonds"].float())
                if model.bond_type_feature:
                    z_init = z_init + model.token_bonds_type(crop_batch["type_bonds"].long())
                
                # Run trunk modules
                s = torch.zeros_like(s_init)
                z = torch.zeros_like(z_init)
                mask = crop_batch["token_pad_mask"].float()
                pair_mask = mask[:, :, None] * mask[:, None, :]
                recycling_steps = 0
                for i in range(recycling_steps + 1):
                    # Apply recycling (minimal)
                    s = s_init + model.s_recycle(model.s_norm(s))
                    z = z_init + model.z_recycle(model.z_norm(z))
                    
                    if model.use_templates:
                        z_t = model.template_module(z, crop_batch, pair_mask, use_kernels=model.use_kernels)
                        inverted_mask = ~crop_batch['token_pair_missing_mask']
                        z = z + z_t * inverted_mask.squeeze(1).unsqueeze(-1).expand_as(z)
                    s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=model.use_kernels)
                    
                # Get diffusion conditioning
                (
                    q,
                    c,
                    to_keys,
                    atom_enc_bias,
                    atom_dec_bias,
                    token_trans_bias,
                    token_trans_z,
                ) = (
                    model.diffusion_conditioning(
                        s_trunk=s,
                        z_trunk=z,
                        relative_position_encoding=relative_position_encoding,
                        feats=crop_batch,
                    )
                )
                
                diffusion_conditioning = {
                    "q": q,
                    "c": c,
                    "to_keys": to_keys,
                    "atom_enc_bias": atom_enc_bias,
                    "atom_dec_bias": atom_dec_bias,
                    "token_trans_bias": token_trans_bias,
                    "token_trans_z": token_trans_z,
                }
                cached_features = self._cache_static_crop_features(s, z, diffusion_conditioning, s_inputs)
                self.crop_feature_cache[cache_key] = file_backed(cached_features, f"features {crop_idx}")
                z = None
        
        # Get actual model (handles DDP wrapping)
        model = self._get_model()
        model.train()  # Set to training mode for diffusion

        feats = crop_batch
        # Guard against silent atom-dimension leakage (e.g. full-structure template coords).
        if "template_coords" in feats and "atom_pad_mask" in feats:
            n_atom_feat = int(feats["atom_pad_mask"].shape[1])
            tc = feats["template_coords"]
            if tc.ndim == 4:
                n_atom_tc = int(tc.shape[2])
            elif tc.ndim == 3:
                n_atom_tc = int(tc.shape[1])
            else:
                n_atom_tc = -1
            if n_atom_tc != n_atom_feat:
                raise RuntimeError(
                    "template_coords/atom_pad_mask atom dim mismatch before den_sample: "
                    f"template_coords.shape={tuple(tc.shape)}, "
                    f"atom_pad_mask.shape={tuple(feats['atom_pad_mask'].shape)}"
                )

        with torch.set_grad_enabled(True):
            struct_out = model.structure_module.den_sample(
                s_trunk=s.float(),
                s_inputs=s_inputs.float(),
                diffusion_conditioning=diffusion_conditioning,
                feats=feats,
                num_sampling_steps=self.model_args["sampling_steps"],
                atom_mask=crop_batch["atom_pad_mask"].float(),
                multiplicity=1,
                max_parallel_samples=1,
                target_density=target_density,
                iteration=iteration,
                atom_weights=atom_radius_weights
            )
        del s, z, s_inputs, diffusion_conditioning
        predicted_coords = struct_out["sample_atom_coords"]
        if iteration == 0:
            initial_cc = struct_out["initial_cc"]
            if isinstance(initial_cc, torch.Tensor):
                initial_cc = float(initial_cc.detach().cpu().item())
            self.crop_initial_cc[crop_idx] = initial_cc
        
        # if self.refine_args.weight_dict["den"] > 0.0 and self.crop_initial_cc[crop_idx] <= 0:
        #     web_log_path = Path(out_dir) / f"{self.pdb_id}_web_log.txt"
        #     with web_log_path.open("a") as f:
        #         f.write(
        #             "Warning: initial CC <= 0. "
        #             "Check if input structure and density map are aligned.\n"
        #         )
        #     raise ValueError("Initial CC <= 0. Please check alignment of structure and density map.")
        return predicted_coords, atom_radius_weights, start_time

    def score_single_crop(self, predicted_coords, atom_radius_weights, crop_batch,
                          target_density=None, iteration=0, data_dir=None, out_dir=None,
                          crop_idx=0, crop_atom_mask=None, start_time=None):
        """Apply global-coordinate updates and losses in canonical crop order."""
        if start_time is None:
            start_time = time.time()
        feats = crop_batch
        crop_predicted_coords_global = predicted_coords[crop_batch['atom_pad_mask']]  # [N_crop_atoms, 3]
        crop_atom_mask_device = crop_atom_mask.to(self.device)  # [N_atoms]
        crop_atom_indices = torch.where(crop_atom_mask_device)[0]  # [N_crop_atoms] - indices in global tensor
        if crop_idx > 0:
            # detach previous global refined coords to avoid conflict with current crop
            self.final_global_refined_coords = self.final_global_refined_coords.detach().requires_grad_(True)
        index_tensor = crop_atom_indices.unsqueeze(0).unsqueeze(-1).expand(1, -1, 3)  # [1, N_crop_atoms, 3]
        src_tensor = crop_predicted_coords_global.unsqueeze(0)  # [1, N_crop_atoms, 3]
        # Ensure index_tensor is long type (required by scatter)
        index_tensor = index_tensor.long()
        self.final_global_refined_coords = self.final_global_refined_coords.scatter(
            dim=1,  # scatter along atom dimension
            index=index_tensor,
            src=src_tensor
        )
        clash_cache = getattr(self, "incremental_clash", None)
        global_clash_evaluator = None
        if clash_cache is not None:
            def global_clash_evaluator(coords, global_feats, **kwargs):
                return clash_cache(coords, global_feats, crop_atom_mask_device,
                                   activation=kwargs.get("activation", "softplus"))
        cc, total_loss, loss_dict , time_loss_dict = refine_loss(
            crop_idx,
            predicted_coords,
            target_density,
            feats,
            self.refine_args,
            geometric_adapter=self.geometric_adapter,  
            geometric_wrapper=self.geometric_wrapper,  
            atom_weights=atom_radius_weights,
            final_global_refined_coords=self.final_global_refined_coords,
            global_feats=self.global_feats,
            use_global_clash=getattr(self, "_use_global_clash_this_run", self.refine_args.use_global_clash),
            user_restraints=self.user_restraints,
            global_clash_evaluator=global_clash_evaluator,
        )

        # Debug: Print crop loss info
        init_cc = self.crop_initial_cc.get(crop_idx, "N/A")
        cc_value = float(cc.detach().cpu().item()) if isinstance(cc, torch.Tensor) else float(cc)
        total_loss_value = float(total_loss.detach().cpu().item()) if isinstance(total_loss, torch.Tensor) else float(total_loss)
        if cc_value > init_cc:
            loss_info = f"⬆ Crop {crop_idx}: init={init_cc:.3f}, cur_cc={cc_value:.3f}, Loss={total_loss_value:.3f}"
        else:
            loss_info = f"⬇ Crop {crop_idx}: init={init_cc:.3f}, cur_cc={cc_value:.3f}, Loss={total_loss_value:.3f}"
        for key, value in loss_dict.items():
            loss_info += f", {key}: {value.item():.3f}"
        end_time = time.time()
        time_crop = end_time - start_time
        loss_info += f", time: {time_crop:.2f} s"
        print(f"    {loss_info}")
        return total_loss, predicted_coords, loss_dict, time_loss_dict
          
    

    def refine_step(self, batch, target_density=None, iteration=0, data_dir=None, out_dir=None):
        """Perform one refinement step."""
        
        # Always use cropping logic for unified handling
        if self.should_use_cropping(batch):
            if self.refine_args.use_molecule_aware_cropping and self.molecule_aware_cropper is not None:
                return self.refine_step_with_molecule_aware_cropping(batch, target_density, iteration, data_dir, out_dir)

    def refine(self, batch, target_density=None, data_dir=None, out_dir=None, cond_early_stop="loss"):
        """
        Perform structure refinement.
        
        Args:
            batch: Input batch data
            target_density: Target density map for CC loss
            
        Returns:
            refined_coords: Refined coordinates
            loss_history: History of losses during refinement
        """
        # print(f"Starting refinement for {self.refine_args.num_recycles} recycles...")
        overall_peak_alloc_gb = 0.0
        overall_peak_reserved_gb = 0.0
        model = self._get_model()
        model.train()  # Set 
        self.global_feats = {}
        for key in [
            "atom_pad_mask",
            "ref_element",
            "atom_to_token",
            "atom_token_index",
            "residue_index",
            "asym_id",
            "template_atom_present_mask",
        ]:
            if key in batch:
                self.global_feats[key] = batch[key].to(self.device)

        # Global clash needs full-graph mapping tensors; if trimmed out for memory,
        # degrade to per-crop clash instead of hard failing on missing keys.
        base_required_keys = {
            "atom_pad_mask",
            "ref_element",
            "residue_index",
            "template_atom_present_mask",
            "asym_id",
        }
        has_mapping = ("atom_to_token" in self.global_feats) or ("atom_token_index" in self.global_feats)
        has_global_clash_inputs = base_required_keys.issubset(self.global_feats.keys()) and has_mapping
        if self.refine_args.use_global_clash and not has_global_clash_inputs:
            missing = sorted(base_required_keys - set(self.global_feats.keys()))
            if not has_mapping:
                missing.append("atom_to_token|atom_token_index")
            print(
                "⚠️  Falling back to per-crop clash; missing global features: "
                + ", ".join(missing)
            )
            self._use_global_clash_this_run = False
        else:
            self._use_global_clash_this_run = self.refine_args.use_global_clash
        # Initialize best results tracking
        best_coords = None
        best_loss = float('inf')
        best_cc = float('-inf')  # Negative infinity
        best_iteration = -1
        best_loss_dict = {}
        
        # Stream crops on-the-fly instead of pre-materializing all crop batches.
        # This keeps memory bounded by one crop at a time.
        if self.refine_args.use_molecule_aware_cropping and self.molecule_aware_cropper is not None:
            if self.crop_first_plans is not None:
                self.cached_crop_info = self.crop_first_plans
            else:
                self.cached_crop_info = self.molecule_aware_cropper.get_molecule_type_aware_crops(batch)

            print(f"Molecule type distribution:")
            mol_type_counts = {}
            for crop in self.cached_crop_info:
                _, _, molecule_type, _ = self._unpack_crop_info(crop)
                mol_type_counts[molecule_type] = mol_type_counts.get(molecule_type, 0) + 1
            for mol_type, count in mol_type_counts.items():
                print(f"  {mol_type}: {count} crops")

            for i, crop in enumerate(self.cached_crop_info):
                _, _, molecule_type, crop_metadata = self._unpack_crop_info(crop)
                print(
                    f"  Crop {i}: {molecule_type} (tokens={crop_metadata['num_tokens']}, "
                    f"sequences={len(crop_metadata['sequences'])}, "
                    f"complete={crop_metadata['is_complete']})"
                )
        else:
            self.cached_crop_info = None
            raise ValueError("No cropping method selected")
        
        
        for iteration in range(self.refine_args.num_recycles):
            # Perform refinement step
            # start_time = time.time()
            if self.accelerator is not None:
                self.accelerator.reset_peak_memory_stats(self.device)
            step_results = self.refine_step(batch, target_density, iteration, data_dir, out_dir)
            # print(f"Time taken for refine_step: {time.time() - start_time:.2f} seconds")
            # Track loss
            current_loss = step_results["total_loss"]
            loss_dict_list = step_results["loss_dic_list"]
            loss_dict_ep = {}
            for k in loss_dict_list[0].keys():
                loss_dict_ep[k] = sum([ld[k] for ld in loss_dict_list]) / len(loss_dict_list)
            line = f"Recycle{iteration:3d}: total loss :{current_loss:.3f} "
            for k, v in loss_dict_ep.items():
                line += f" {k}: {v:.3f} "
            print(line)
            time_loss_dict_ep = {}
            time_loss_dict_list = step_results["time_loss_dict_list"]
            for k in time_loss_dict_list[0].keys():
                time_loss_dict_ep[k] = sum([ld[k] for ld in time_loss_dict_list]) / len(time_loss_dict_list)
            time_line = f"Time: "
            for k, v in time_loss_dict_ep.items():
                time_line += f" {k}: {v:.3f} "
            print(time_line)
            if self.accelerator is not None:
                peak_alloc_gb = self.accelerator.max_memory_allocated(self.device) / (1024 ** 3)
                peak_reserved_gb = self.accelerator.max_memory_reserved(self.device) / (1024 ** 3)
                overall_peak_alloc_gb = max(overall_peak_alloc_gb, peak_alloc_gb)
                overall_peak_reserved_gb = max(overall_peak_reserved_gb, peak_reserved_gb)

            self.loss_history.append(current_loss)
            
            # Check for improvement and save best results
            if cond_early_stop == "loss":
                if current_loss < best_loss - self.refine_args.min_improvement:
                    best_loss = current_loss
                    best_cc = loss_dict_ep["CC"]
                    best_coords = step_results["predicted_coords"].clone()
                    best_iteration = iteration
                    best_loss_dict = {
                        k: v.detach().clone() if torch.is_tensor(v) else v
                        for k, v in loss_dict_ep.items()
                    }
                    self.patience_counter = 0
                    # print(f"New best loss: {best_loss:.6f} at iteration {iteration}")
                else:
                    self.patience_counter += 1
            elif cond_early_stop == "cc":
                if loss_dict_ep["CC"] > best_cc + self.refine_args.min_improvement:
                    best_loss = current_loss
                    best_cc = loss_dict_ep["CC"]
                    best_coords = step_results["predicted_coords"].clone()
                    best_iteration = iteration
                    best_loss_dict = {
                        k: v.detach().clone() if torch.is_tensor(v) else v
                        for k, v in loss_dict_ep.items()
                    }
                    self.patience_counter = 0
                    # print(f"New best CC: {best_cc:.6f} at iteration {iteration}")
                else:
                    self.patience_counter += 1
            else:
                raise ValueError(f"Invalid condition early stop: {cond_early_stop}")
       
                
            # Early stopping
            if self.patience_counter >= self.refine_args.early_stopping_patience:
                print(f"Early stopping at iteration {iteration} (no improvement for {self.patience_counter} steps)")
                break
        if self._multi_gpu_runner is not None:
            self._multi_gpu_runner.close()
            self._multi_gpu_runner = None
        model = self._get_model()
        model.eval()  # Set back 
        
        # Save best results info to refiner object for external access
        self.best_iteration = best_iteration
        self.best_loss = best_loss
        self.best_cc = best_cc
        self.best_loss_dict = best_loss_dict
        self.overall_peak_alloc_gb = overall_peak_alloc_gb
        self.overall_peak_reserved_gb = overall_peak_reserved_gb
        # Return best results if available, otherwise return last results
        if best_coords is not None:
            print(f"Returning best results from iteration {best_iteration} with loss {best_loss:.6f}")
            return best_coords, self.loss_history
        else:
            print(f"No improvement found, returning last iteration results")
            return step_results["predicted_coords"], self.loss_history
        
    def _save_checkpoint(self, iteration, coords, best_loss=None, best_iteration=None):
        """Save refinement checkpoint."""
        model = self._get_model()
        checkpoint = {
            'iteration': iteration,
            'model_state_dict': {k: v for k, v in model.state_dict().items() if 'structure_module' in k},
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss_history': self.loss_history,
            'best_loss': best_loss if best_loss is not None else self.best_loss,
            'best_iteration': best_iteration,
            'coords': coords,
            'is_best': best_iteration == iteration if best_iteration is not None else False
        }
        
        checkpoint_path = f"refine_checkpoint_iter_{iteration}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        if best_iteration == iteration:
            print(f"Saved BEST checkpoint: {checkpoint_path} (loss: {best_loss:.6f})")
        else:
            print(f"Saved checkpoint: {checkpoint_path}")
