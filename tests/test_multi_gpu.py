"""Gradient/optimizer correctness; CPU replicas do not emulate CUDA autograd."""
import copy
from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from CryoNetRefine.model import engine as engine_module
from CryoNetRefine.model.multi_gpu import (
    MultiGPUCrops,
    clone_model_to_device,
    collect_crop_gradients,
    synchronize_parameters,
    validate_warm_model,
)


CROPS = ((0, 1, 2), (2, 3), (1, 4, 5, 6), (0, 5))
TWO_GPUS = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two visible CUDA devices"
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([
            [0.8, 0.2, -0.1], [0.1, 1.1, 0.3], [-0.2, 0.4, 0.9],
        ], dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64))
        self.unused = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        self.frozen = nn.Parameter(torch.tensor([0.15], dtype=torch.float64), requires_grad=False)
        self.register_buffer("shift", torch.tensor([0.05], dtype=torch.float64))
        self.structure_module = nn.Identity()

    def forward(self, coords):
        return coords @ self.weight + self.bias + self.frozen + self.shift


class RecordingAdamW(torch.optim.AdamW):
    def __init__(self, model):
        super().__init__(model.parameters(), lr=0.013, betas=(0.7, 0.91), weight_decay=0.17)
        self.model = model
        self.gradients = []

    def step(self, closure=None):
        self.gradients.append({
            name: None if p.grad is None else p.grad.detach().clone()
            for name, p in self.model.named_parameters()
        })
        return super().step(closure)


def _template(device="cpu"):
    return (torch.arange(21, dtype=torch.float64, device=device).reshape(1, 7, 3) / 11
            + torch.tensor([0.1, -0.2, 0.3], device=device))


def _crop_batch(crop_idx, device="cpu"):
    indices = torch.tensor(CROPS[crop_idx], device=device)
    # A padded atom must never overwrite a global atom or contribute to loss.
    coords = torch.cat((_template(device)[:, indices], torch.full(
        (1, 1, 3), 123.0, dtype=torch.float64, device=device)), dim=1)
    return {
        "template_coords": coords,
        "atom_pad_mask": torch.tensor([[True] * len(indices) + [False]], device=device),
        "token_pad_mask": torch.ones(1, len(indices) + 2, dtype=torch.bool, device=device),
        "crop_id": crop_idx,
    }


def _feature_key(crop_idx):
    batch = _crop_batch(crop_idx)
    return (f"cropfirst_v1_crop_{crop_idx}_tokens_{batch['token_pad_mask'].shape[1]}_"
            f"atoms_{batch['atom_pad_mask'].shape[1]}")


def _global_loss(coords):
    delta = coords[:, :, None, :] - coords[:, None, :, :]
    pair = (delta.square().sum(-1) - 0.7).square().mean()
    # Atoms 0 and 6 never occur in the same crop.
    restraint = ((coords[:, 0] - coords[:, 6]).square().sum(-1) - 1.3).square().mean()
    return 0.3 * pair + 0.8 * restraint


class FakeEngine:
    # Exercise the actual split scorer, including its feats binding and scatter.
    score_single_crop = engine_module.Engine.score_single_crop

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.model = TinyModel().to(self.device)
        self.optimizer = RecordingAdamW(self.model)
        self.global_template_coords_cache = _template(self.device)
        self.crop_batch_cache = {i: True for i in range(len(CROPS))}
        self.crop_feature_cache = {_feature_key(i): True for i in range(len(CROPS))}
        self.crop_atom_types_cache = {}
        self.crop_initial_cc = dict.fromkeys(range(len(CROPS)), 0.0)
        self.crop_first_featurizer = None
        self.refine_args = SimpleNamespace(use_global_clash=True)
        self.geometric_adapter = self.geometric_wrapper = None
        self.global_feats = {"sentinel": object()}
        self.user_restraints = object()
        self.completed = []
        self.signals = {}

    def _get_model(self):
        return self.model

    def _unpack_crop_info(self, info):
        return info, None, None, None

    def _get_crop_first_batch(self, batch, info):
        mask = torch.zeros(7, dtype=torch.bool)
        mask[list(CROPS[info])] = True
        return _crop_batch(info), mask, None

    def predict_single_crop(self, crop_batch, target_density, iteration, crop_idx):
        prediction = self.model(crop_batch["template_coords"])
        # Force completion of crop 1 before crop 0 without timing assumptions.
        if crop_idx == 0:
            assert self.signals[iteration].wait(timeout=15), "second worker did not finish"
        self.completed.append((iteration, crop_idx))
        if crop_idx == 1:
            self.signals[iteration].set()
        return prediction, torch.ones_like(prediction[..., 0]), time.time()


def _install_loss(monkeypatch, owner):
    observations = []

    def refine_loss(crop_idx, predicted, density, feats, args, **kwargs):
        assert feats["crop_id"] == crop_idx
        assert args is owner.refine_args
        assert kwargs["global_feats"] is owner.global_feats
        assert kwargs["user_restraints"] is owner.user_restraints
        assert kwargs["use_global_clash"] is True
        coords = kwargs["final_global_refined_coords"]
        previous = (owner.global_template_coords_cache.clone() if crop_idx == 0
                    else observations[-1][1].clone())
        previous[:, list(CROPS[crop_idx])] = predicted[feats["atom_pad_mask"]].detach()
        torch.testing.assert_close(coords.detach(), previous)
        loss = _global_loss(coords)
        if crop_idx:
            # No path may remain to the preceding crop's prediction graph.
            assert torch.autograd.grad(
                loss, observations[-1][2], retain_graph=True, allow_unused=True,
            )[0] is None
        predicted.retain_grad()
        observations.append((crop_idx, coords.detach().clone(), predicted))
        return loss * 0, loss, {"global": loss}, {"score": 0.0}

    monkeypatch.setattr(engine_module, "refine_loss", refine_loss)
    return observations


def _cpu_runner(monkeypatch, owner, count):
    # Only CUDA contexts/accounting are replaced. step(), _predict(), scorer,
    # parameter synchronization, gradient collection and AdamW are production code.
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda device: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    runner = MultiGPUCrops.__new__(MultiGPUCrops)
    runner.engine = owner
    runner.accelerator = torch.cuda
    runner.devices = [torch.device("cpu")] * count
    runner.workers = [owner]
    runner.densities = [None] * count
    for _ in range(count - 1):
        worker = copy.copy(owner)
        worker.model = copy.deepcopy(owner.model)
        runner.workers.append(worker)
    return runner


def _serial_recycle(model, optimizer):
    # Independent ordered assignment oracle: no production scorer or helpers.
    assembled = _template(next(model.parameters()).device)
    refined = torch.zeros_like(assembled)
    losses = []
    snapshots = []
    optimizer.zero_grad(set_to_none=True)
    for i, indices in enumerate(CROPS):
        predicted = model(_crop_batch(i, assembled.device)["template_coords"])[:, :-1]
        assembled = assembled.detach().clone()
        assembled[:, list(indices)] = predicted
        loss = _global_loss(assembled)
        losses.append(loss.detach())
        snapshots.append(assembled.detach().clone())
        refined[:, list(indices)] = predicted.detach()
        (loss / len(CROPS)).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return refined, torch.stack(losses).mean().item(), snapshots


def _assert_optimizer_equal(actual, expected):
    assert len(actual.gradients) == len(expected.gradients)
    for name, param in actual.model.named_parameters():
        reference = dict(expected.model.named_parameters())[name]
        torch.testing.assert_close(param.cpu(), reference.cpu(), rtol=1e-11, atol=1e-12)
        grad, ref_grad = actual.gradients[-1][name], expected.gradients[-1][name]
        if name in ("unused", "frozen"):
            assert grad is ref_grad is None
            assert param not in actual.state and reference not in expected.state
        else:
            torch.testing.assert_close(grad.cpu(), ref_grad.cpu(), rtol=1e-11, atol=1e-12)
            assert grad.abs().sum() > 0
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(actual.state[param][key].cpu(),
                                           expected.state[reference][key].cpu(),
                                           rtol=1e-11, atol=1e-12)
            assert actual.state[param]["step"].item() == len(actual.gradients)
        assert param.grad is None


def _check_recycles(monkeypatch, owner, runner):
    reference = copy.deepcopy(owner.model)
    optimizer = RecordingAdamW(reference)
    observations = _install_loss(monkeypatch, owner)
    for recycle in range(3):
        owner.signals[recycle] = threading.Event()
        owner.optimizer.zero_grad(set_to_none=True)
        owner.final_global_refined_coords = owner.global_template_coords_cache.clone()
        expected_coords, expected_loss, snapshots = _serial_recycle(reference, optimizer)
        result = runner.step({}, list(range(len(CROPS))), None, recycle, None, None)
        assert [item[0] for item in observations[-len(CROPS):]] == list(range(len(CROPS)))
        for observation, snapshot in zip(observations[-len(CROPS):], snapshots):
            torch.testing.assert_close(observation[1].cpu(), snapshot.cpu())
            assert observation[2].grad is not None
            assert observation[2].grad.abs().sum() > 0
            assert torch.count_nonzero(observation[2].grad[:, -1]) == 0
        finished = [i for iteration, i in owner.completed if iteration == recycle]
        assert finished.index(1) < finished.index(0)
        torch.testing.assert_close(result["predicted_coords"].cpu(), expected_coords.cpu())
        assert result["predicted_coords"].requires_grad is False
        assert result["total_loss"] == pytest.approx(expected_loss, rel=1e-12)
        assert len(result["loss_dic_list"]) == len(CROPS)
        assert all(isinstance(x["global"], float) for x in result["loss_dic_list"])
        assert len(owner.optimizer.gradients) == recycle + 1
        _assert_optimizer_equal(owner.optimizer, optimizer)
        for worker in runner.workers[1:]:
            assert all(p.grad is None for p in worker.model.parameters())
        assert owner.last_multi_gpu_stats["completed_recycles"] == recycle + 1


@pytest.mark.parametrize("replica_count", [2, 3])
def test_cpu_step_matches_serial_gradients_and_adamw(monkeypatch, replica_count):
    owner = FakeEngine()
    runner = _cpu_runner(monkeypatch, owner, replica_count)
    _check_recycles(monkeypatch, owner, runner)


def test_collect_adds_without_averaging_or_aliasing_and_clears_replica():
    primary = TinyModel()
    replica = copy.deepcopy(primary)
    first = torch.full_like(replica.weight, 2.0)
    replica.weight.grad = first
    replica.bias.grad = torch.full_like(replica.bias, 3.0)
    primary.bias.grad = torch.full_like(primary.bias, 5.0)
    collect_crop_gradients(primary, replica)
    torch.testing.assert_close(primary.weight.grad, torch.full_like(primary.weight, 2.0))
    torch.testing.assert_close(primary.bias.grad, torch.full_like(primary.bias, 8.0))
    first.zero_()
    assert primary.weight.grad.abs().sum() > 0
    replica.weight.grad = torch.full_like(replica.weight, -0.5)
    collect_crop_gradients(primary, replica)
    torch.testing.assert_close(primary.weight.grad, torch.full_like(primary.weight, 1.5))
    torch.testing.assert_close(primary.bias.grad, torch.full_like(primary.bias, 8.0))
    assert all(p.grad is None for p in replica.parameters())
    assert primary.unused.grad is primary.frozen.grad is None


def test_synchronize_copies_trainable_parameters_and_buffers_clears_all_grads():
    primary = TinyModel()
    replicas = [copy.deepcopy(primary), copy.deepcopy(primary)]
    with torch.no_grad():
        primary.weight.add_(0.7)
        primary.unused.add_(1)
        primary.shift.add_(0.9)
        for replica in replicas:
            # Frozen weights are deliberately excluded from synchronization.
            replica.frozen.add_(2)
            for param in replica.parameters():
                param.grad = torch.ones_like(param)
    synchronize_parameters(primary, replicas)
    for replica in replicas:
        for name, param in replica.named_parameters():
            assert param.grad is None
            if param.requires_grad:
                torch.testing.assert_close(param, dict(primary.named_parameters())[name])
                assert param.data_ptr() != dict(primary.named_parameters())[name].data_ptr()
        torch.testing.assert_close(replica.frozen, primary.frozen + 2)
        torch.testing.assert_close(replica.shift, primary.shift)
        assert replica.shift.data_ptr() != primary.shift.data_ptr()


def test_cpu_clone_preserves_ties_flags_and_gradient_collection_parity():
    class TiedModel(TinyModel):
        def __init__(self):
            super().__init__()
            self.alias = nn.Module()
            self.alias.register_parameter("weight", self.weight)
            self.alias.register_parameter("frozen", self.frozen)
            self.alias.register_buffer("shift", self.shift, persistent=False)

        def forward(self, coords):
            return super().forward(coords) + coords @ self.alias.weight + self.alias.shift

    primary = TiedModel().eval()
    for param in primary.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    replica = clone_model_to_device(primary, torch.device("cpu"))
    assert replica is not primary and replica.training is False
    assert replica.weight is replica.alias.weight
    assert replica.frozen is replica.alias.frozen
    assert replica.shift is replica.alias.shift
    assert "shift" in replica.alias._non_persistent_buffers_set
    for name, param in replica.named_parameters():
        source = dict(primary.named_parameters())[name]
        torch.testing.assert_close(param, source)
        assert param.data_ptr() != source.data_ptr()
        assert param.requires_grad == source.requires_grad
        assert param.is_leaf and param.grad is None
    for name, buffer in replica.named_buffers():
        source = dict(primary.named_buffers())[name]
        torch.testing.assert_close(buffer, source)
        assert buffer.data_ptr() != source.data_ptr()

    reference = copy.deepcopy(primary)
    primary.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    first, second = _template(), _template() * 0.4 - 0.2
    primary(first).square().mean().backward()
    replica(second).square().mean().backward()
    (reference(first).square().mean() + reference(second).square().mean()).backward()
    collect_crop_gradients(primary, replica)
    for name, param in primary.named_parameters():
        expected = dict(reference.named_parameters())[name].grad
        if name in ("unused", "frozen"):
            assert param.grad is expected is None
        else:
            torch.testing.assert_close(param.grad, expected, rtol=1e-12, atol=1e-12)
    assert all(param.grad is None for param in replica.parameters())
    weight_before, shift_before = primary.weight.detach().clone(), primary.shift.clone()
    with torch.no_grad():
        replica.alias.weight.add_(1)
        replica.alias.shift.add_(1)
    torch.testing.assert_close(primary.weight, weight_before)
    torch.testing.assert_close(primary.shift, shift_before)


def test_close_clears_primary_and_replica_gradients_and_releases_workers(monkeypatch):
    owner = FakeEngine()
    runner = _cpu_runner(monkeypatch, owner, 3)
    models = [worker.model for worker in runner.workers]
    for model in models:
        for param in model.parameters():
            param.grad = torch.ones_like(param)
    runner.close()
    assert runner.workers == [] and runner.densities == []
    assert all(param.grad is None for model in models for param in model.parameters())
    runner.close()


@pytest.mark.parametrize("cache, message", [
    ("crop_batch_cache", "serial crop-first cache"),
    ("crop_feature_cache", "serial static-feature cache"),
])
def test_step_rejects_cold_cache_before_prediction(monkeypatch, cache, message):
    owner = FakeEngine()
    runner = _cpu_runner(monkeypatch, owner, 2)
    getattr(owner, cache).clear()
    with pytest.raises(RuntimeError, match=message):
        runner.step({}, [0], None, 1, None, None)
    assert owner.completed == []
    assert owner.optimizer.gradients == []


@pytest.mark.parametrize("dimension", ["tokens", "atoms"])
def test_step_requires_exact_static_feature_dimensions(monkeypatch, dimension):
    owner = FakeEngine()
    runner = _cpu_runner(monkeypatch, owner, 2)
    key = _feature_key(0)
    actual_size = _crop_batch(0)[f"{'token' if dimension == 'tokens' else 'atom'}_pad_mask"].shape[1]
    owner.crop_feature_cache.pop(key)
    owner.crop_feature_cache[key.replace(f"{dimension}_{actual_size}",
                                        f"{dimension}_{actual_size + 1}")] = True
    with pytest.raises(RuntimeError, match="serial static-feature cache"):
        runner.step({}, [0], None, 1, None, None)
    assert owner.completed == []
    assert owner.optimizer.gradients == []


@pytest.mark.parametrize("module", [nn.Dropout(0.1), nn.Dropout2d(0.2), nn.BatchNorm1d(3)])
def test_warm_model_rejects_stochastic_or_running_statistics(module):
    model = TinyModel()
    model.structure_module = nn.Sequential(nn.Identity(), module)
    # eval() is insufficient: warm diffusion must be safe independently of mode.
    model.eval()
    with pytest.raises(ValueError, match="dropout=0|BatchNorm"):
        validate_warm_model(model)


def test_warm_model_allows_zero_dropout_and_ignores_frozen_trunk():
    model = TinyModel()
    model.structure_module = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0))
    model.frozen_trunk = nn.Sequential(nn.Dropout(0.5), nn.BatchNorm1d(3))
    validate_warm_model(model)


@TWO_GPUS
def test_cuda_remote_prediction_copy_backward_and_gradient_gather(monkeypatch):
    owner = FakeEngine("cuda:0")
    remote = copy.deepcopy(owner.model).to("cuda:1")
    reference = copy.deepcopy(owner.model)
    observations = _install_loss(monkeypatch, owner)
    owner.final_global_refined_coords = owner.global_template_coords_cache.clone()
    batch = _crop_batch(0, "cuda:0")
    prediction = remote(batch["template_coords"].to("cuda:1"))
    prediction.retain_grad()
    copied = prediction.to("cuda:0")
    mask = torch.tensor([True, True, True, False, False, False, False], device="cuda:0")
    loss, _, _, _ = owner.score_single_crop(
        copied, torch.ones_like(copied[..., 0]), batch, crop_atom_mask=mask,
    )
    loss.backward()
    assert prediction.grad is not None and prediction.grad.abs().sum() > 0
    assert observations[0][2].grad is not None
    assert remote.weight.grad is not None and remote.weight.grad.abs().sum() > 0
    collect_crop_gradients(owner.model, remote)
    assembled = _template("cuda:0")
    assembled[:, :3] = reference(batch["template_coords"])[:, :-1]
    _global_loss(assembled).backward()
    for name in ("weight", "bias"):
        torch.testing.assert_close(dict(owner.model.named_parameters())[name].grad,
                                   dict(reference.named_parameters())[name].grad)
    assert all(p.grad is None for p in remote.parameters())


@TWO_GPUS
def test_cuda_real_runner_matches_serial_despite_reverse_completion(monkeypatch):
    owner = FakeEngine("cuda:0")
    runner = MultiGPUCrops(owner, 2, None)
    try:
        _check_recycles(monkeypatch, owner, runner)
    finally:
        runner.close()
