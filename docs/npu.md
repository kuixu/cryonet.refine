# Ascend NPU inference

`main.py --npu` explicitly selects native `torch_npu` devices. Without this
option the existing CUDA/CPU selection is unchanged. A missing NPU runtime or
device is an error; an NPU request never falls back to CPU inference.

```bash
python main.py input.cif --target_density map.mrc --resolution 4.36 \
    --npu --out_dir result
```

Use `--npu --gpus 2` (or another allocated count) for parallel warm crop
prediction. The first recycle remains serial to populate the original caches.
Crop scoring, global clash, backward order and optimizer updates retain the
CUDA implementation's ordering. Counts must fit the visible allocation.

## Runtime

Use an aarch64 Python/PyTorch installation with matching `torch_npu` and CANN,
plus the regular CCTBX, RDKit and Lightning dependencies. Source CANN's
`set_env.sh` and preserve its `PYTHONPATH` additions: overwriting them can cause
`No module named tbe` during device initialization. `main.py` loads CCTBX and
RDKit before torch_npu to avoid the observed native-library import conflict.

On 35p, the prepared environment can currently be loaded with:

```bash
cd /mnt/cryonet/data3/xk/exp/cryonet_sup_dev/cryonet.refine_fast
source .runtime/multigpu_22p_35p_20261218/npu_env.sh
"$CRYONET_NPU_PYTHON" main.py input.cif --target_density map.mrc \
    --resolution 4.36 --npu --out_dir result
```

The `.runtime` environment is local setup, not part of the source distribution.
It references an existing read-only CCTBX installation and an isolated Python
dependency directory; no existing shared Python environment is overwritten.
35p exposes the shared checkout as `/mnt/cryonet/data3/...`, not `/data3/...`.

Submit to the NPU partition/reservation with `--gres=npu:N`. Make
`ASCEND_RT_VISIBLE_DEVICES` match the exact physical device indices allocated
by Slurm before Python starts. Logical `npu:0` then refers to the first allocated
device. The compatibility launcher in `.runtime` checks this allocation.

## Numerics

Network operations use float32, with HF32 disabled. CCTBX-derived bond, angle,
nonbonded and plane restraints, and RamaZ score accumulation, retain float64 on CPU, with a
differentiable copy back to the NPU model. Incremental global-clash pair sums
also retain CPU float64 accumulation. This favors numerical preservation over
maximal NPU speed. No global-clash term or scientific weight is disabled.
`CRYONET_REFINE_COMPILE_CLASH=1` retains the eager implementation on NPU;
the CUDA Inductor kernel is used only on its existing supported devices.

Hardware checks live in `tests/test_npu.py`; they skip on non-NPU machines.
Passing compatibility checks does not establish CUDA/NPU scientific
equivalence or a speedup on the full large-complex benchmark.

## Large-complex clash enumeration

`CRYONET_REFINE_SPATIAL_CLASH=1` selects an optional exact-FP32 spatial
broad phase for the ordered global clash sum. The default remains the tiled
incremental implementation. A CPU KD-tree enumerates pairs within
`radius_i + radius_j + 12` angstroms. This is not a physical clash cutoff:
outside that conservative bound the original float32 softplus/sigmoid and
their derivatives already underflow to zero. Finite coordinate/radius bounds
are checked; unsupported precision or bounds fall back to the reference.
Every retained pair uses the original formula, sequence-neighbor exclusion,
normalization, and FP64 sum. New and previous coordinates are searched
separately so moving atoms cannot enter or leave the candidate set unnoticed.

This avoids transferring dense, mostly zero pair matrices from NPU to CPU.
Only sparse weights need CPU FP64 reduction. Scoring order, global-coordinate
detach behavior, loss weights and optimizer steps remain unchanged. Sparse
gradient reduction can differ at float32 roundoff; bitwise identity is not
promised. Small structures may be slower because of tree construction overhead.

`tests/test_spatial_clash.py` covers overlapping updates, positive long-range
tails, pairs entering/leaving support, chain neighbors, invalid atoms, dtype
fallback, and zero forward/backward tails on allocated NPUs. Benchmark logs
under `.runtime/multigpu_22p_35p_20261218/clash-probe-*` compare the real full
420,743-atom input, initial score, and active-coordinate gradients. These
kernel checks do not establish final 300-recycle structure quality.

## Verified on 35p (2026-12-18)

The real checkpoint completed two-recycle inference with global clash enabled
on an extracted 32-residue, 244-atom peptide and a synthetic map:

| Slurm job | NPUs | Result |
| --- | --- | --- |
| 8043 | 1 | Finished; final CIF parsed successfully |
| 8042 | 2 | Finished; warm prediction executed on both devices; final CIF parsed successfully |

Both final CIFs contain 244 atoms and have the same SHA256:
`7bc43f42f0024fa09c7abca4387b5657fb40cc1e74d7533df6ccf3c8fee83e7b`.
Six NPU hardware regression tests passed in Slurm job 8046, covering density
gradients, double-precision restraints and RamaZ, incremental clash, and
cross-device gradient collection. The CPU regression suite passed 35 tests.

Logs, inputs, CIF outputs and machine-readable reports are under
`.runtime/multigpu_22p_35p_20261218/npu-check-<job>/` (logs are alongside these
directories). These are compatibility checks, not a full-complex accuracy or
performance benchmark. Production recycle counts and job inputs were not changed.
