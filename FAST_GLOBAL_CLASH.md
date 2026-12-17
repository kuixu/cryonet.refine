# Incremental global clash on fast

## Scope

`origin/main` through `af260d1` was merged into `fast` with merge commit
`20d4383`. Existing fast optimizations are retained. No deployment checkout or
production job input is changed by this implementation.

The global clash objective stays enabled (`CRYONET_REFINE_DISABLE_GLOBAL_CLASH=0`).
No distance cutoff, pair subsampling, lower recycle count, or reduced input is
introduced. The implementation preserves the global scalar loss and gradients
that reach the current crop's model parameters, within floating point reduction
error. Gradients for detached background coordinates are not preserved because
they do not reach model parameters.

## Algorithm

For active crop atoms A and background B, the full sum is AA + AB + BB. Only AA
and AB change when the current crop is scattered into the global coordinates.
Initialize the full sum once per recycle using the existing reference function;
then subtract old AA/AB and add new AA/AB. Retain BB as a detached constant.
Cache atom validity, radii, chain and residue indices. Use bounded pair tiles,
checkpointed backward, and float64 delta accumulation; retain float32 public
outputs and the original per-1000-global-atoms normalization. Pair masks are
rebuilt during checkpointed backward instead of retaining a quadratic-size mask
across all tiles. For crops covering at least half the valid atoms, use the
reference directly and refresh the cache. Non-float32 coordinates use the
reference to retain its low-precision gradient reduction behavior.

The cache resets on every recycle because the engine resets its global
coordinate assembly. Never share it between independent structures. Between
calls, only atoms in the supplied active mask may have changed; this invariant
is provided by the engine's scatter operation, including overlapping crops.

## Controls

- `CRYONET_REFINE_INCREMENTAL_CLASH=1` (default on fast): incremental path.
- `CRYONET_REFINE_INCREMENTAL_CLASH=0`: reference full recomputation.
- `CRYONET_REFINE_COMPILE_CLASH=1`: optional torch.compile fusion of the pair
  kernel and reduction, including backward. Default off, since compiler and
  CUDA support differ between nodes. Compilation overhead belongs to cold runs.
- `CRYONET_REFINE_CLASH_TILE_SIZE`: default 1024 for eager, 4096 for compiled
  execution. This bounds pair temporaries, not the number of atoms considered.

Compilation was tested on cn4 using GCC 9.5 and a matching modern linker.
Its system GCC 4.8 lacks `stdatomic.h`; the shared Conda compiler's embedded
sysroot also points to its original build machine. It needs `--sysroot=/`,
the host `/usr/lib64/` startup objects, and the shared Conda linker to compile
Triton's launcher. The test supplied these through job-local CC/CXX wrappers;
no shared environment or system compiler was modified. Set up a working
toolchain before enabling compilation on another node. Eager mode does not
require any compiler configuration.

## Reference investigation

Inspected https://github.com/sokrypton/colabfold-cuda at
`1ca029dba6dbe4502531eeda8c0c8f866e385113`, including `af3/src/glu80.cuh`.
Applicable principles: tile pair computations, fuse pointwise/reduction work,
cache invariant metadata, and avoid repeating invariant work. No upstream source
code or weights are copied. Its SM80-specific BF16/GEMM kernels cannot be used
as-is on V100; this implementation retains a portable PyTorch path. CUDA graph
capture of the entire refinement loop is not enabled: crop shapes, sequential
coordinate updates, and geometric restraint calls require additional validation.

## Verification and limits

45 focused tests pass: overlapping crop updates, both activation functions,
masked atoms, chain-aware neighbor exclusions, dense/chunked references, current
crop and scatter-to-model parameter gradients, one-hot and compact features,
empty input, large-crop fallback, activation changes, geometry failure handling,
and engine fast paths. Half-precision input retains the reference path.

`tests/benchmark_incremental_clash.py` compares the reference and incremental
loss plus backward using real coordinates. The benchmark uses declared active
atom masks; it is not a full diffusion or 300-recycle modeling experiment.
The source model is the complete 420,743-atom input of
`cn4mt_3975_261207_a8237141`, SHA256
`f80c44d63b2bfe89d984f4553f01d8a6e53b969c01977bcc8b9f7de99f0927ca`.

Prewarmed measurements below exclude crop 0 (CUDA/compilation cold start and
global-cache initialization). Times are seconds for clash forward plus backward,
not whole refinement or diffusion:

| GPU / path | Global atoms / active atoms | Reference | Optimized | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A100 80GB, eager | 420743 / 8000 | 32.44 | 9.05 | 3.58x |
| A100 80GB, compiled, tile 4096 | 420743 / 30000 | 32.43-32.53 | 1.98-3.23 | 10.0-16.4x |
| V100 32GB, eager | 30000 / 1000 | 0.367 | 0.0631 | 5.81x |

The complete-model eager comparison has maximum loss difference `3.052e-5`
and active-atom gradient difference `7.451e-9`. Peak allocated CUDA memory in
the measured steady crops was 1.23 GiB reference vs 0.286 GiB incremental;
these exclude the diffusion model and its activations. The first complete-model
incremental evaluation took 18.98 seconds including cache initialization,
versus 34.84 seconds for the first reference call.

The larger-crop compiled run has maximum loss difference `6.104e-5` and
active-atom gradient difference `3.540e-8`. Steady-crop peak allocated CUDA
memory was 0.298 GiB. Its first incremental call was 22.95 seconds, including
global-cache initialization and compilation. Only two subsequent crops were
timed per workload: these ranges are observations, not throughput guarantees.
Some additional shape specialization can still occur in the second crop.

Raw local logs: `.runtime/clash-full-final.txt` (Slurm 177139),
`.runtime/clash-v100.txt` (177140). Intermediate compile tests include
`.runtime/clash-compiled-toolchain.txt` (177137) and
`.runtime/clash-full-compiled-final.txt` (177141, 1024-sized tiles).
The final compiled test is `.runtime/clash-full-compiled-tile4096.txt` (177146).
These local scratch logs are not source files.

Example kernel benchmark, from this repository with the refinement environment:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python tests/benchmark_incremental_clash.py /path/to/model.pdb \
  --atoms 420743 --active 8000 --crops 3
```

The benchmark asserts agreement for every crop, synchronizes CUDA around each
timing, and records device, input SHA256, loss/gradient error, and CUDA memory.
Its masks select declared contiguous atom ranges; they are kernel workloads,
not a replay of the model's spatial crop planner.

Full-run wall time, optimized coordinates, CC, and geometry quality still need a
paired end-to-end comparison. Kernel-level agreement alone does not establish
identical final refinement trajectories or a whole-job speedup.
