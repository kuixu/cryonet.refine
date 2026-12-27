"""Exact crop updates to a global pair sum; no distance cutoff approximation."""
import os
from functools import lru_cache

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from CryoNetRefine.data import const


def _pair_sum(x, y, ri, rj, res_i, res_j, chain_i, chain_j, diagonal, softplus):
    distance = ((x[:, None] - y[None, :]).square().sum(-1) + 1e-6).sqrt()
    raw = -10.0 * (distance - (ri[:, None] + rj[None, :]) + 0.4)
    weight = F.softplus(raw) if softplus else torch.sigmoid(raw)
    if res_i is not None:
        keep = ~((chain_i[:, None] == chain_j[None, :]) &
                 ((res_i[:, None] - res_j[None, :]).abs() <= 1))
        weight = weight * keep
    if diagonal:
        weight = weight.triu(1)
    if weight.device.type == 'npu':
        weight = weight.cpu()
    return weight.sum(dtype=torch.float64)


@lru_cache(maxsize=1)
def _compiled_pair_sum():
    # Explicit opt-in: compiler/toolchain support varies between compute nodes.
    return torch.compile(_pair_sum, fullgraph=True, dynamic=True)


class IncrementalClash:
    """One instance per recycle, with immutable atom metadata.

    Only the declared active atoms may change between calls. The detached
    background has no path to the model parameters; active-pair gradients are
    recomputed for each crop. Pair contributions are accumulated in float64 to
    avoid drift from repeated subtraction of large global sums.
    """

    def __init__(self, reference, chunk_size=None):
        self.reference = reference
        compile_enabled = os.environ.get('CRYONET_REFINE_COMPILE_CLASH', '0') == '1'
        self.compile_enabled = compile_enabled
        self.chunk_size = (chunk_size if chunk_size is not None else int(os.environ.get(
            'CRYONET_REFINE_CLASH_TILE_SIZE', '4096' if compile_enabled else '1024')))
        if self.chunk_size < 1:
            raise ValueError('Clash tile size must be positive')
        self.previous = None
        self.kernel = _pair_sum

    def _prepare(self, coords, feats):
        # CUDA's opt-in compiler is not an NPU backend. Keep the same eager
        # formula and CPU float64 accumulation on Ascend.
        self.kernel = (_compiled_pair_sum() if self.compile_enabled and
                       coords.device.type != 'npu' else _pair_sum)
        n = min(coords.shape[1], feats['atom_pad_mask'].shape[1],
                feats['template_atom_present_mask'].numel())
        valid = (feats['atom_pad_mask'].reshape(-1)[:n].bool() &
                 feats['template_atom_present_mask'].reshape(-1)[:n].bool())
        self.indices = valid.nonzero().flatten()
        table = torch.zeros(const.num_elements, device=coords.device, dtype=torch.float32)
        table[1:1 + len(const.vdw_radii)] = torch.tensor(
            const.vdw_radii, device=coords.device, dtype=torch.float32)
        element = feats['ref_element'].to(coords.device)
        if element.ndim == 3:
            self.radii = (element.float()[:, :n][:, self.indices] @ table[:, None]).flatten()
        else:
            self.radii = table[element.reshape(-1)[:n][self.indices].long().clamp(0, const.num_elements - 1)]
        self.residue = self.chain = None
        if 'residue_index' in feats:
            if 'atom_to_token' in feats:
                token = feats['atom_to_token'][:, :n].argmax(-1).flatten()[self.indices]
            elif 'atom_token_index' in feats:
                token = feats['atom_token_index'].flatten()[:n][self.indices].long()
            else:
                return
            if 'asym_id' not in feats:
                raise ValueError('asym_id is required for chain-aware clash neighbor exclusion')
            self.residue = feats['residue_index'].flatten()[token]
            self.chain = feats['asym_id'].flatten()[token]

    def _affected(self, xyz, active, activation, previous=None):
        a = active.nonzero().flatten()
        b = (~active).nonzero().flatten()
        total = xyz.sum() * 0.0
        if xyz.device.type == 'npu':
            total = total.cpu().double()
        # Active-active pairs once, followed by active-background pairs once.
        for group, triangular in ((a, True), (b, False)):
            for i in range(0, len(a), self.chunk_size):
                ii = a[i:i + self.chunk_size]
                for j in range(i if triangular else 0, len(group), self.chunk_size):
                    jj = group[j:j + self.chunk_size]
                    ri, rj = self.radii[ii], self.radii[jj]
                    res_i = res_j = chain_i = chain_j = None
                    if self.residue is not None:
                        res_i, res_j = self.residue[ii], self.residue[jj]
                        chain_i, chain_j = self.chain[ii], self.chain[jj]

                    # Checkpoint small metadata, not an O(tile_size**2) pair mask.
                    metadata = (ri, rj, res_i, res_j, chain_i, chain_j,
                                triangular and i == j, activation == 'softplus')
                    args = (xyz[ii], xyz[jj], *metadata)
                    if torch.is_grad_enabled():
                        value = checkpoint(self.kernel, *args, use_reentrant=False)
                    else:
                        value = self.kernel(*args)
                    if previous is not None:
                        with torch.no_grad():
                            old = self.kernel(previous[ii], previous[jj], *metadata)
                        value = value - old
                    total = total + value
        return total

    def __call__(self, coords, feats, active_mask, activation='softplus'):
        if activation not in ('softplus', 'sigmoid'):
            raise ValueError(f'Unknown clash activation: {activation}')
        if coords.dtype != torch.float32:
            # Half-precision atom gradients are sensitive to pair reduction order.
            self.previous = None
            return self.reference(coords, feats, activation=activation)
        if getattr(self, 'activation', activation) != activation:
            self.previous = None
        self.activation = activation
        if self.previous is None:
            self._prepare(coords, feats)
        xyz = coords[0, self.indices]
        active = active_mask.flatten()[self.indices].bool()
        if len(self.indices) and 2 * int(active.sum()) >= len(self.indices):
            # Computing old and new affected pairs loses its advantage here.
            score, count = self.reference(coords, feats, activation=activation)
            self.previous = xyz.detach().clone()
            self.total = count.detach().cpu().double() if coords.device.type == 'npu' else count.detach().double()
            return score, count
        if self.previous is None:
            with torch.no_grad():
                _, count = self.reference(coords, feats, activation=activation)
                self.total = count.detach().cpu().double() if coords.device.type == 'npu' else count.detach().double()
            current = self._affected(xyz, active, activation)
            # Keep the reference value but use only the active-pair gradient.
            result = self.total + (current - current.detach())
        else:
            delta = self._affected(xyz, active, activation, previous=self.previous)
            result = self.total + delta
        self.previous = xyz.detach().clone()
        self.total = result.detach()
        count = result.float().to(coords.device)
        return count * (1000.0 / max(len(self.indices), 1)), count
