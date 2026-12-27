"""Parallel warm crop prediction with serial global losses and gradient addition."""
import copy
from concurrent.futures import ThreadPoolExecutor
import time

import torch
from CryoNetRefine.accelerator import device_api


def move_tensors(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors(item, device) for item in value)
    return value


@torch.no_grad()
def collect_crop_gradients(primary, replica):
    """Add one crop's gradients in reference order, without rank averaging."""
    primary_params = dict(primary.named_parameters())
    for name, param in replica.named_parameters():
        if param.grad is None:
            continue
        destination = primary_params[name]
        gradient = param.grad.detach().to(destination.device)
        if destination.grad is None:
            destination.grad = gradient.clone()
        else:
            destination.grad.add_(gradient)
        param.grad = None


@torch.no_grad()
def synchronize_parameters(primary, replicas):
    reference = dict(primary.named_parameters())
    buffers = dict(primary.named_buffers())
    for replica in replicas:
        for name, param in replica.named_parameters():
            if param.requires_grad:
                param.copy_(reference[name])
            param.grad = None
        for name, buffer in replica.named_buffers():
            buffer.copy_(buffers[name])


def clone_model_to_device(model, device):
    """Clone directly onto the destination without a temporary GPU0 model."""
    memo = {}
    for param in model.parameters():
        memo[id(param)] = torch.nn.Parameter(
            param.detach().to(device=device, copy=True), requires_grad=param.requires_grad
        )
    for buffer in model.buffers():
        memo[id(buffer)] = buffer.detach().to(device=device, copy=True)
    return copy.deepcopy(model, memo)


def validate_warm_model(model):
    # Warm diffusion must not depend on worker-specific random draws or running
    # statistics. The stochastic frozen trunk runs only in the serial cold pass.
    for module in model.structure_module.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p > 0:
            raise ValueError("Multi-GPU warm prediction requires diffusion dropout=0")
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            raise ValueError("Multi-GPU warm prediction does not support diffusion BatchNorm")


class MultiGPUCrops:
    """One bounded prediction graph per device; one original optimizer owner.

    Tensor copies retain autograd across devices. Predictions may finish in any
    order, but scoring, backward and parameter-gradient addition follow the
    original crop order. Earlier global coordinates stay detached as before.
    """

    def __init__(self, engine, count, target_density):
        validate_warm_model(engine._get_model())
        self.engine = engine
        primary = torch.device(engine.device)
        self.accelerator = device_api(primary)
        if self.accelerator is None:
            raise ValueError("Parallel crop prediction requires CUDA or NPU devices")
        primary_index = primary.index if primary.index is not None else self.accelerator.current_device()
        indices = [primary_index] + [i for i in range(self.accelerator.device_count()) if i != primary_index]
        self.devices = [torch.device(primary.type, i) for i in indices[:count]]
        if len(self.devices) != count:
            raise ValueError("Insufficient visible GPUs")
        self.workers = [engine]
        self.densities = [target_density]
        for device in self.devices[1:]:
            worker = copy.copy(engine)
            worker.model = clone_model_to_device(engine._get_model(), device)
            worker.device = device
            worker.gpu_count = 1
            worker._multi_gpu_runner = None
            worker.crop_batch_cache = dict(engine.crop_batch_cache)
            worker.crop_feature_cache = dict(engine.crop_feature_cache)
            worker.crop_atom_types_cache = dict(engine.crop_atom_types_cache)
            worker.crop_initial_cc = dict(engine.crop_initial_cc)
            worker.crop_first_featurizer = copy.deepcopy(engine.crop_first_featurizer)
            self.workers.append(worker)
            # Warm den_sample skips initial CC; all actual map losses run on
            # the coordinator against the original complete density.
            self.densities.append(None)

    def close(self):
        for worker in self.workers:
            worker._get_model().zero_grad(set_to_none=True)
        self.workers = []
        self.densities = []

    def _predict(self, slot, crop_batch, iteration, crop_idx):
        worker = self.workers[slot]
        with self.accelerator.device(self.devices[slot]):
            return worker.predict_single_crop(
                crop_batch, self.densities[slot], iteration, crop_idx
            )

    def step(self, batch, crops, target_density, iteration, data_dir, out_dir):
        from CryoNetRefine.model.engine import _detach_metric_dict

        owner = self.engine
        primary = owner._get_model()
        self.accelerator.synchronize(self.devices[0])
        synchronize_parameters(primary, [worker._get_model() for worker in self.workers[1:]])
        for device in self.devices:
            self.accelerator.synchronize(device)
            self.accelerator.reset_peak_memory_stats(device)
        refined = torch.zeros_like(owner.global_template_coords_cache)
        losses, timings = [], []
        total = 0.0
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
            for offset in range(0, len(crops), len(self.workers)):
                pending = []
                for slot, info in enumerate(crops[offset:offset + len(self.workers)]):
                    worker = self.workers[slot]
                    crop_idx, _, _, _ = owner._unpack_crop_info(info)
                    # A cache miss would re-enter stochastic featurization out of
                    # reference order, so fail explicitly rather than change it.
                    if crop_idx not in worker.crop_batch_cache:
                        raise RuntimeError("Multi-GPU prediction requires the serial crop-first cache")
                    crop_batch, atom_mask, _ = worker._get_crop_first_batch(batch, info)
                    cache_key = (
                        f"cropfirst_v1_crop_{crop_idx}_"
                        f"tokens_{crop_batch['token_pad_mask'].shape[1]}_"
                        f"atoms_{crop_batch['atom_pad_mask'].shape[1]}"
                    )
                    if cache_key not in worker.crop_feature_cache:
                        raise RuntimeError("Multi-GPU prediction requires the serial static-feature cache")
                    crop_batch = move_tensors(crop_batch, self.devices[slot])
                    pending.append((slot, crop_idx, crop_batch, atom_mask,
                                    pool.submit(self._predict, slot, crop_batch, iteration, crop_idx)))
                while pending:
                    slot, crop_idx, crop_batch, atom_mask, future = pending.pop(0)
                    predicted, radii, prediction_start = future.result()
                    # Keep the CopyBackward edge: detaching here would silently
                    # discard the global-restraint gradient to remote models.
                    predicted = predicted.to(owner.device)
                    crop_batch = move_tensors(crop_batch, owner.device)
                    atom_mask = atom_mask.to(owner.device)
                    loss, coords, metrics, times = owner.score_single_crop(
                        predicted, radii.to(owner.device), crop_batch, target_density,
                        iteration, data_dir, out_dir, crop_idx, atom_mask, prediction_start
                    )
                    refined[atom_mask.unsqueeze(0)] = coords[crop_batch['atom_pad_mask']].detach()
                    scaled_loss = loss / len(crops)
                    total += float(scaled_loss.detach().cpu().item())
                    losses.append(_detach_metric_dict(metrics))
                    timings.append(_detach_metric_dict(times))
                    scaled_loss.backward()
                    if slot:
                        collect_crop_gradients(primary, self.workers[slot]._get_model())
                    # Release this graph before admitting another prediction group.
                    del future, scaled_loss, loss, coords, predicted, crop_batch, radii
        owner.optimizer.step()
        owner.optimizer.zero_grad(set_to_none=True)
        owner.last_multi_gpu_stats = {
            'gpu_count': len(self.devices), 'completed_recycles': iteration + 1,
            'seconds': time.monotonic() - started,
            'devices': [dict(device=str(device),
                             peak_allocated_bytes=self.accelerator.max_memory_allocated(device),
                             peak_reserved_bytes=self.accelerator.max_memory_reserved(device))
                        for device in self.devices],
        }
        print('Multi-GPU recycle:', owner.last_multi_gpu_stats, flush=True)
        return dict(total_loss=total, loss_dic_list=losses, time_loss_dict_list=timings,
                    predicted_coords=refined)
