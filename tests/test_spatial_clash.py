"""Exact FP32 spatial pruning; only active-coordinate gradients are promised."""
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from CryoNetRefine.data import const
from CryoNetRefine.loss.loss import probe_style_clash_loss
from CryoNetRefine.loss.spatial_clash import SpatialClash


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _features(n):
    return {
        "atom_pad_mask": torch.ones(1, n, dtype=torch.bool),
        "template_atom_present_mask": torch.ones(1, n, dtype=torch.bool),
        "ref_element": torch.full((1, n), 6),
    }


def _compare(cache, coords, feats, active, activation="softplus"):
    actual, count = cache(coords, feats, active, activation=activation)
    expected, expected_count = probe_style_clash_loss(coords, feats, activation=activation)
    torch.testing.assert_close(actual.reshape(()), expected.reshape(()), rtol=2e-6, atol=1e-4)
    torch.testing.assert_close(count.reshape(()), expected_count.reshape(()), rtol=2e-6, atol=1e-5)
    ga, = torch.autograd.grad(actual.sum(), coords, retain_graph=True)
    ge, = torch.autograd.grad(expected.sum(), coords)
    torch.testing.assert_close(ga[:, active], ge[:, active], rtol=1e-5, atol=2e-4)
    return actual, count, ga, ge


@pytest.mark.parametrize("activation", ["softplus", "sigmoid"])
@pytest.mark.parametrize("pair_chunk_size", [1, 7, 262144])
def test_overlapping_crops_values_and_active_gradients(activation, pair_chunk_size):
    generator = torch.Generator().manual_seed(71)
    n = 23
    xyz = torch.randn(1, n, 3, generator=generator) * 3
    feats = _features(n)
    feats.update(atom_token_index=torch.arange(n).reshape(1, n),
                 residue_index=(torch.arange(n) % 6).reshape(1, n),
                 asym_id=(torch.arange(n) // 6).reshape(1, n))
    feats["atom_pad_mask"][0, -1] = False
    feats["template_atom_present_mask"][0, 0] = False
    cache = SpatialClash(probe_style_clash_loss, pair_chunk_size=pair_chunk_size)
    for step in range(12):
        active = torch.zeros(n, dtype=torch.bool)
        active[(torch.arange(7) + step * 3) % n] = True
        xyz[:, active] += torch.randn(1, int(active.sum()), 3, generator=generator) * 0.4
        _compare(cache, xyz.clone().requires_grad_(), feats, active, activation)


@pytest.mark.parametrize("activation", ["softplus", "sigmoid"])
def test_far_to_near_and_near_to_far_updates(activation):
    xyz = torch.tensor([[[0., 0., 0.], [30., 0., 0.], [100., 0., 0.],
                         [150., 0., 0.], [200., 0., 0.], [250., 0., 0.]]])
    feats = _features(6)
    active = torch.tensor([False, True, False, False, False, False])
    cache = SpatialClash(probe_style_clash_loss, pair_chunk_size=1)
    for distance in (30., 8., 2.7, 30., 2.9, 8., 30.):
        xyz[0, 1, 0] = distance
        _, count, ga, _ = _compare(cache, xyz.clone().requires_grad_(), feats, active, activation)
        if distance < 10:
            assert ga[:, active].abs().sum().item() > 0
        else:
            torch.testing.assert_close(count, torch.zeros_like(count), atol=1e-5, rtol=0)


@pytest.mark.parametrize("activation", ["softplus", "sigmoid"])
@pytest.mark.parametrize("distance", [8., 10.])
def test_positive_far_tails_are_not_pruned(activation, distance):
    coords = torch.tensor([[[0., 0., 0.], [distance, 0., 0.]]], requires_grad=True)
    active = torch.tensor([True, False])
    actual, count, ga, ge = _compare(
        SpatialClash(probe_style_clash_loss, pair_chunk_size=1), coords, _features(2), active, activation)
    expected, expected_count = probe_style_clash_loss(coords, _features(2), activation=activation)
    assert expected_count.item() > 0
    assert count.item() > 0
    assert ga[:, active].abs().sum().item() > 0
    # Ordinary absolute tolerances would allow dropping these tiny FP32 tails.
    torch.testing.assert_close(count.reshape(()), expected_count.reshape(()), rtol=1e-5, atol=0)
    torch.testing.assert_close(actual.reshape(()), expected.reshape(()), rtol=1e-5, atol=0)
    torch.testing.assert_close(ga[:, active], ge[:, active], rtol=1e-5, atol=0)


@pytest.mark.parametrize("mapping", ["index", "dense"])
@pytest.mark.parametrize("chains,residues,excluded", [
    ([1, 1], [831, 831], True), ([1, 1], [831, 832], True),
    ([1, 1], [831, 833], False), ([1, 2], [831, 831], False),
    ([1, 2], [831, 832], False),
])
def test_chain_neighbors_and_cross_chain_pairs(mapping, chains, residues, excluded):
    coords = torch.tensor([[[0., 0., 0.], [2.898, 0., 0.]]], requires_grad=True)
    feats = _features(2)
    feats.update(residue_index=torch.tensor([residues]), asym_id=torch.tensor([chains]))
    if mapping == "dense":
        feats["atom_to_token"] = torch.eye(2).unsqueeze(0)
        feats["ref_element"] = F.one_hot(feats["ref_element"], const.num_elements)
    else:
        feats["atom_token_index"] = torch.tensor([[0, 1]])
    _, count, ga, _ = _compare(SpatialClash(probe_style_clash_loss), coords, feats,
                              torch.tensor([True, False]))
    assert (count.item() == 0) == excluded
    assert (ga[:, :1].abs().sum().item() == 0) == excluded


def test_missing_and_invalid_atoms_and_mismatched_padding_lengths():
    coords = torch.tensor([[[0., 0., 0.], [float("nan"), 0., 0.], [2.8, 0., 0.],
                            [4., 1., 0.], [float("inf"), 0., 0.], [7., 0., 0.],
                            [9., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]]])
    feats = _features(9)
    feats["atom_pad_mask"] = torch.tensor([[True, False, True, True, True, True, True, True]])
    feats["template_atom_present_mask"] = torch.tensor([[[True, True, True, True, False, True, True]]])
    cache = SpatialClash(probe_style_clash_loss, pair_chunk_size=2)
    for step in range(3):
        active = (torch.arange(9) + step) % 3 == 0
        coords[:, active] += 0.1
        _, _, ga, _ = _compare(cache, coords.clone().requires_grad_(), feats, active)
        assert torch.isfinite(ga).all()
        assert ga[:, [1, 4, 7, 8]].abs().sum().item() == 0


@pytest.mark.parametrize("n,valid", [(0, True), (1, True), (5, False)])
def test_empty_or_single_valid_atom(n, valid):
    feats = _features(n)
    feats["template_atom_present_mask"].fill_(valid)
    cache = SpatialClash(probe_style_clash_loss)
    for enabled in (True, False):
        coords = torch.zeros(1, n, 3, requires_grad=True)
        active = torch.full((n,), enabled, dtype=torch.bool)
        score, count, _, _ = _compare(cache, coords, feats, active)
        assert score.item() == count.item() == 0


def test_half_precision_falls_back_and_resets_state():
    reference = Mock(wraps=probe_style_clash_loss)
    cache = SpatialClash(reference, pair_chunk_size=2)
    feats = _features(8)
    xyz = torch.randn(1, 8, 3, generator=torch.Generator().manual_seed(5))
    active = torch.arange(8) < 2
    for dtype, activation in ((torch.float32, "softplus"), (torch.float16, "softplus"),
                              (torch.float16, "sigmoid"), (torch.float32, "sigmoid"),
                              (torch.float32, "softplus")):
        xyz[:, active] += 0.1
        current = xyz.to(dtype).detach().requires_grad_()
        before = reference.call_count
        _compare(cache, current, feats, active, activation)
        if dtype == torch.float16:
            assert reference.call_count == before + 1
            assert reference.call_args.kwargs["activation"] == activation


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("activation", ["softplus", "sigmoid"])
def test_distant_pairs_are_exactly_zero(device, activation):
    if device == "npu":
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            pytest.skip("requires an allocated Ascend NPU")
        from CryoNetRefine.accelerator import initialize_npu
        initialize_npu()
    radius = 2 * const.vdw_radii[5] + 12
    xyz = torch.tensor([[[0., 0., 0.], [radius + 1, 0., 0.],
                         [2 * (radius + 1), 0., 0.]]], device=device)
    feats = {key: value.to(device) for key, value in _features(3).items()}
    active = torch.tensor([True, False, False], device=device)
    cache = SpatialClash(probe_style_clash_loss, pair_chunk_size=1)
    for step in range(2):
        xyz[:, 0, 1] = step * 0.1
        score, count, ga, ge = _compare(cache, xyz.clone().requires_grad_(), feats, active, activation)
        assert score.item() == count.item() == 0
        assert ga[:, active].abs().sum().item() == 0
        assert ge[:, active].abs().sum().item() == 0
