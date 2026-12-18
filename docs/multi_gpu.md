# Multi-GPU crop prediction

`main.py --gpus N` enables single-process crop prediction across N visible CUDA
devices. The default is one GPU, which retains the serial path. For example:

```bash
CUDA_VISIBLE_DEVICES=0,1 python main.py model.pdb \
  --target_density map.mrc --resolution 4.36 --max_tokens 3900 \
  --recycles 300 --use_global_clash --gpus 2
```

For eight GPUs, expose eight devices and change only `--gpus 8`. Each device
holds a model replica and at most one crop prediction graph. GPU0 additionally
holds the complete density, global coordinates, losses and optimizer state.
Available memory on GPU0 limits the crop size; GPU memory is not pooled.

The complete first recycle executes serially, preserving the feature-building
RNG order and building the same CPU caches as the serial implementation.
Subsequent recycles predict crops concurrently in bounded groups. The coordinator
assembles coordinates, scores global/local losses, runs backward and adds
parameter gradients in the original crop order. Cross-device tensor copies
preserve autograd. One AdamW update occurs per recycle, without rank averaging.
Frozen features remain cached, while trainable parameters synchronize before
each warm recycle. Missing caches and stochastic diffusion modules are rejected.

This preserves the mathematical objective, crop order, detached coordinate
history and optimizer schedule. Floating-point differences across hardware and
kernels remain possible. Max tokens changes crop boundaries and must therefore
match between comparison arms. Real CUDA tests cover gradient transfer and
ordered updates on small models; these do not establish full-case scientific
equivalence or B200 throughput. Compare full output structures, map fit and
geometry before deployment. Warm prediction is parallel; cold features, global
losses and backward remain serial, so linear speedup is not expected.

The isolated zxx benchmark uses job
`261208_235317_80_6f9b2414eaa91544f4ced04e037b3961`, the full model and map,
resolution 4.36, max tokens 3900, 300 maximum recycles and global clash enabled.
The original early stopping remains enabled. Both arms share all other CLI
defaults and environment settings. Separate output folders and source hashes
prevent experimental output from replacing production results.
