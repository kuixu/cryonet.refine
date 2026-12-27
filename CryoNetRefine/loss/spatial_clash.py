"""Spatial enumeration of every numerically nonzero FP32 clash pair.

This is not a physical distance cutoff. Outside radius_i + radius_j + 12,
the original FP32 activation and its derivative underflow to zero (raw < -124).
The extra margin covers FP32 distance rounding for bounded finite inputs.
All retained pairs use the original formula and FP64 accumulation.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from CryoNetRefine.loss.incremental_clash import IncrementalClash


def _sparse_pair_sum(xyz, radii, pairs, softplus):
    i, j = pairs.unbind(1)
    distance = ((xyz[i] - xyz[j]).square().sum(-1) + 1e-6).sqrt()
    raw = -10.0 * (distance - (radii[i] + radii[j]) + 0.4)
    weight = F.softplus(raw) if softplus else torch.sigmoid(raw)
    if weight.device.type == 'npu':
        weight = weight.cpu()
    return weight.sum(dtype=torch.float64)


class SpatialClash(IncrementalClash):
    """Same ordered incremental sum, with an exact FP32 zero-pair broad phase."""

    def __init__(self, reference, pair_chunk_size=262144):
        super().__init__(reference)
        if pair_chunk_size < 1:
            raise ValueError('Pair chunk size must be positive')
        self.pair_chunk_size = pair_chunk_size
        self.last_stats = {}

    def _pairs(self, xyz_cpu, active):
        tree = cKDTree(xyz_cpu)
        active_indices = np.flatnonzero(active)
        maximum_radius = float(self.radii_cpu.max(initial=0))
        for offset in range(0, len(active_indices), 128):
            indices = active_indices[offset:offset + 128]
            neighbors = tree.query_ball_point(
                xyz_cpu[indices], self.radii_cpu[indices] + maximum_radius + 12.0,
                eps=0, workers=1, return_sorted=True)
            for i, candidates in zip(indices, neighbors):
                j = np.asarray(candidates, dtype=np.int64)
                keep = (j != i) & (~active[j] | (j > i))
                if self.residue_cpu is not None:
                    keep &= ~((self.chain_cpu[i] == self.chain_cpu[j]) &
                              (np.abs(self.residue_cpu[i] - self.residue_cpu[j]) <= 1))
                j = j[keep]
                if len(j):
                    yield np.column_stack((np.full_like(j, i), j))

    def _sum(self, xyz, xyz_cpu, active, activation):
        total = xyz.sum() * 0.0
        if xyz.device.type == 'npu':
            total = total.cpu().double()
        buffered, count = [], 0
        pair_count = 0

        def evaluate(parts):
            pairs = torch.from_numpy(np.concatenate(parts)).to(xyz.device)
            if torch.is_grad_enabled():
                return checkpoint(_sparse_pair_sum, xyz, self.radii, pairs,
                                  activation == 'softplus', use_reentrant=False)
            return _sparse_pair_sum(xyz, self.radii, pairs, activation == 'softplus')

        for pairs in self._pairs(xyz_cpu, active):
            buffered.append(pairs)
            count += len(pairs)
            pair_count += len(pairs)
            if count >= self.pair_chunk_size:
                total = total + evaluate(buffered)
                buffered, count = [], 0
        if buffered:
            total = total + evaluate(buffered)
        self.last_stats['enumerated_pairs'] = self.last_stats.get('enumerated_pairs', 0) + pair_count
        return total

    def __call__(self, coords, feats, active_mask, activation='softplus'):
        if activation not in ('softplus', 'sigmoid'):
            raise ValueError(f'Unknown clash activation: {activation}')
        if coords.dtype != torch.float32:
            self.previous = None
            return self.reference(coords, feats, activation=activation)
        if getattr(self, 'activation', activation) != activation:
            self.previous = None
        self.activation = activation
        if self.previous is None:
            self._prepare(coords, feats)
            self.radii_cpu = self.radii.detach().cpu().numpy().astype(np.float64)
            self.residue_cpu = None if self.residue is None else self.residue.cpu().numpy()
            self.chain_cpu = None if self.chain is None else self.chain.cpu().numpy()
        xyz = coords[0, self.indices]
        xyz_cpu = xyz.detach().cpu().numpy().astype(np.float64)
        # The broad-phase guarantee applies only to finite, bounded FP32 data.
        if (not np.isfinite(xyz_cpu).all() or np.abs(xyz_cpu).max(initial=0) > 1e5
                or not np.isfinite(self.radii_cpu).all()
                or np.abs(self.radii_cpu).max(initial=0) > 1e3):
            self.previous = None
            return self.reference(coords, feats, activation=activation)
        active = active_mask.flatten()[self.indices].detach().cpu().numpy().astype(bool)
        self.last_stats = dict(valid_atoms=len(xyz), active_atoms=int(active.sum()), enumerated_pairs=0)
        if self.previous is None:
            with torch.no_grad():
                self.total = self._sum(xyz, xyz_cpu, np.ones(len(xyz), dtype=bool), activation)
            current = self._sum(xyz, xyz_cpu, active, activation)
            result = self.total + (current - current.detach())
        else:
            current = self._sum(xyz, xyz_cpu, active, activation)
            with torch.no_grad():
                old = self._sum(self.previous, self.previous_cpu, active, activation)
            result = (self.total - old) + current
        self.previous = xyz.detach().clone()
        self.previous_cpu = xyz_cpu
        self.total = result.detach()
        count = result.float().to(coords.device)
        return count * (1000.0 / max(len(self.indices), 1)), count
