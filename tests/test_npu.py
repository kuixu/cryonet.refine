"""Run on allocated Ascend devices; CPU runs skip these hardware checks."""
import copy
from types import SimpleNamespace

import pytest
import torch

from CryoNetRefine.accelerator import initialize_npu
from CryoNetRefine.libs.geometry.GeoMetric import GeoMetric
from CryoNetRefine.libs.density.density import DensityInfo, mol_atom_density_th
from CryoNetRefine.loss.loss import compute_overall_cc_loss, probe_style_clash_loss
from CryoNetRefine.loss.incremental_clash import _pair_sum, IncrementalClash
from CryoNetRefine.model.multi_gpu import clone_model_to_device, collect_crop_gradients


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="requires an allocated Ascend NPU")


def test_pair_sum_preserves_float64_reduction_and_gradient():
    initialize_npu()
    generator = torch.Generator().manual_seed(72)
    cpu = torch.randn(6, 3, generator=generator, requires_grad=True)
    npu = cpu.detach().to("npu:0").requires_grad_()
    radii = torch.full((6,), 1.7)
    def calculate(x):
        r = radii.to(x.device)
        return _pair_sum(x, x, r, r, None, None, None, None, True, True)
    expected, actual = calculate(cpu), calculate(npu)
    assert actual.device.type == "cpu"
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(npu.grad.cpu(), cpu.grad, atol=2e-5, rtol=1e-5)


def _cached_geometry():
    # Proxy tensors isolate device handling from file/library setup. The
    # separate integration check exercises real CCTBX interpretation.
    metric = GeoMetric.__new__(GeoMetric)
    metric._rmsd_failed_cache_keys = set()
    metric._rmsd_cache_key = "cached"
    metric._rmsd_grm_cache = object()
    metric._rmsd_sites_cart_cache = object()
    metric._energies_sites_cache = None
    metric._rmsd_perm_tensor_cache = torch.arange(4)
    metric._rmsd_device_tensor_cache = {}
    metric._bond_i_cpu = torch.tensor([0, 1])
    metric._bond_j_cpu = torch.tensor([1, 2])
    metric._bond_ideal_cpu = torch.tensor([1.5, 1.4], dtype=torch.float64)
    metric._angle_i_cpu = torch.tensor([0])
    metric._angle_j_cpu = torch.tensor([1])
    metric._angle_k_cpu = torch.tensor([2])
    metric._angle_ideal_cpu = torch.tensor([110.], dtype=torch.float64)
    metric._nb_i_cpu = torch.tensor([0])
    metric._nb_j_cpu = torch.tensor([3])
    metric._nb_vdw_cpu = torch.tensor([3.], dtype=torch.float64)
    metric._planes_cpu = (torch.tensor([[0, 1, 2, 3]]),)
    return metric


def test_geometry_cpu_double_fallback_keeps_npu_gradients():
    initialize_npu()
    cpu = torch.tensor([[0., 0., 0.], [1.4, .1, .2], [1.6, 1.5, .3],
                        [.1, 1.2, .4]], requires_grad=True)
    npu = cpu.detach().to("npu:0").requires_grad_()
    expected = _cached_geometry().compute_bond_angle_rmsd_from_pdb(
        "unused", cpu, cache_key="cached", include_planarity=True)
    actual = _cached_geometry().compute_bond_angle_rmsd_from_pdb(
        "unused", npu, cache_key="cached", include_planarity=True)
    for key in expected:
        assert actual[key].dtype == torch.float64
        assert actual[key].device.type == "cpu"
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    sum(expected.values()).backward()
    sum(actual.values()).backward()
    torch.testing.assert_close(npu.grad.cpu(), cpu.grad, atol=0, rtol=0)


def test_two_npu_replica_gradients():
    api = initialize_npu()
    if api.device_count() < 2:
        pytest.skip("requires two allocated NPUs")
    cpu = torch.nn.Linear(4, 3)
    primary = copy.deepcopy(cpu).to("npu:0")
    replica = clone_model_to_device(primary, torch.device("npu:1"))
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
    cpu(x).square().sum().backward()
    replica(x.to("npu:1")).to("npu:0").square().sum().backward()
    collect_crop_gradients(primary, replica)
    for name, param in primary.named_parameters():
        torch.testing.assert_close(param.grad.cpu(), dict(cpu.named_parameters())[name].grad,
                                   rtol=1e-5, atol=1e-5)
    assert all(p.grad is None for p in replica.parameters())


def test_density_cc_and_gradient_match_cpu():
    initialize_npu()
    cpu = torch.tensor([[[1.2, 2.1, 3.4], [4.3, 3.2, 2.5],
                         [3.4, 6.2, 3.1]]], requires_grad=True)
    weights = torch.tensor([6., 7., 8.])
    density, offset = mol_atom_density_th(cpu[0].detach() + .15, weights)
    def calculate(coords):
        device = coords.device
        target = DensityInfo(density=density.to(device), offset=offset.to(device),
                             voxel_size_tensor=torch.ones(3, device=device),
                             resolution=3., device=device)
        feats = dict(atom_pad_mask=torch.ones(1, 3, device=device, dtype=torch.bool))
        return compute_overall_cc_loss(coords, [target], feats, weights.to(device))
    npu = cpu.detach().to("npu:0").requires_grad_()
    expected_cc, expected_loss = calculate(cpu)
    actual_cc, actual_loss = calculate(npu)
    torch.testing.assert_close(actual_cc.cpu(), expected_cc, atol=1e-5, rtol=1e-5)
    expected_loss.backward()
    actual_loss.backward()
    torch.testing.assert_close(npu.grad.cpu(), cpu.grad, atol=1e-5, rtol=1e-4)


def test_ramaz_retains_double_scores_and_gradients():
    initialize_npu()
    cpu = torch.tensor([[-61., -42.], [-72., 135.], [-80., 110.],
                        [-58., -38.], [-92., 120.], [-64., -40.]], requires_grad=True)
    npu = cpu.detach().to("npu:0").requires_grad_()
    def calculate(angles):
        metric = GeoMetric()
        metric.phi_psi = angles
        metric.prot_len = 8
        metric.prot = SimpleNamespace(aatype=torch.zeros(8, dtype=torch.long))
        metric.get_rama_types = lambda: torch.zeros(6, dtype=torch.long)
        metric.get_secondary_structure_labels = lambda _: torch.tensor([0, 1, 2, 0, 1, 2, 0, 0])
        return metric.ramaz_loss("unused")
    expected, actual = calculate(cpu), calculate(npu)
    for key in expected:
        assert actual[key].device.type == "cpu"
        assert actual[key].dtype == torch.float64
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    expected["whole_z_score"].backward()
    actual["whole_z_score"].backward()
    assert cpu.grad.abs().sum() > 0
    torch.testing.assert_close(npu.grad.cpu(), cpu.grad, atol=0, rtol=0)


def test_incremental_npu_clash_preserves_active_gradients(monkeypatch):
    initialize_npu()
    # Existing CUDA optimization settings must not select CUDA Inductor on NPU.
    monkeypatch.setenv("CRYONET_REFINE_COMPILE_CLASH", "1")
    coords = torch.randn(1, 12, 3, generator=torch.Generator().manual_seed(71))
    coords = coords.to("npu:0")
    feats = dict(atom_pad_mask=torch.ones(1, 12, device="npu:0", dtype=torch.bool),
                 template_atom_present_mask=torch.ones(1, 12, device="npu:0", dtype=torch.bool),
                 ref_element=torch.full((1, 12), 6, device="npu:0"))
    cache = IncrementalClash(probe_style_clash_loss, chunk_size=4)
    for step in range(3):
        active = ((torch.arange(12) + step) % 3 == 0).to("npu:0")
        coords[:, active] += .02
        current = coords.detach().clone().requires_grad_()
        actual, _ = cache(current, feats, active)
        expected, _ = probe_style_clash_loss(current, feats, activation="softplus")
        ga, = torch.autograd.grad(actual, current, retain_graph=True)
        ge, = torch.autograd.grad(expected, current)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(ga[:, active], ge[:, active], rtol=1e-5, atol=2e-4)
        assert cache.kernel is _pair_sum
        assert cache.total.dtype == torch.float64
        assert cache.total.device.type == "cpu"
