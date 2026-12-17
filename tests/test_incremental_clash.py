import pytest
import torch

from CryoNetRefine.loss.loss import probe_style_clash_loss
from CryoNetRefine.loss.incremental_clash import IncrementalClash


@pytest.mark.parametrize('activation', ['sigmoid', 'softplus'])
@pytest.mark.parametrize('chunk', [4, 32])
@pytest.mark.parametrize('reference_chunk', [8, 5000])
def test_overlapping_crop_values_and_gradients(activation, chunk, reference_chunk):
    torch.manual_seed(71)
    n = 23
    xyz = torch.randn(1, n, 3)
    feats = {
        'atom_pad_mask': torch.ones(1, n, dtype=torch.bool),
        'template_atom_present_mask': torch.ones(1, n, dtype=torch.bool),
        'ref_element': torch.full((1, n), 6),
        'atom_token_index': torch.arange(n).reshape(1, n),
        'residue_index': (torch.arange(n) % 6).reshape(1, n),
        'asym_id': (torch.arange(n) // 6).reshape(1, n),
    }
    feats['atom_pad_mask'][0, -1] = False
    feats['template_atom_present_mask'][0, 0] = False
    def reference(x, f, **kwargs):
        return probe_style_clash_loss(x, f, chunk_size=reference_chunk, **kwargs)
    cache = IncrementalClash(reference, chunk_size=chunk)
    for step in range(12):
        active = (torch.arange(n) + step) % 3 == 0
        xyz[:, active] += torch.randn_like(xyz[:, active]) * 0.1
        current = xyz.clone().requires_grad_()
        actual, count = cache(current, feats, active, activation)
        expected, expected_count = reference(current, feats, activation=activation)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(count, expected_count, rtol=2e-6, atol=1e-5)
        ga = torch.autograd.grad(actual.sum(), current, retain_graph=True)[0]
        ge = torch.autograd.grad(expected.sum(), current)[0]
        torch.testing.assert_close(ga[:, active], ge[:, active], rtol=1e-5, atol=2e-4)


def test_empty_model():
    coords = torch.empty(1, 0, 3, requires_grad=True)
    feats = {'atom_pad_mask': torch.empty(1, 0, dtype=torch.bool),
             'template_atom_present_mask': torch.empty(1, 0, dtype=torch.bool),
             'ref_element': torch.empty(1, 0, dtype=torch.long)}
    score, _ = IncrementalClash(probe_style_clash_loss)(coords, feats, torch.empty(0, dtype=torch.bool))
    assert score.item() == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_scatter_preserves_model_parameter_gradients(dtype):
    torch.manual_seed(5)
    n = 20
    baseline = torch.randn(1, n, 3).to(dtype)
    feats = {
        'atom_pad_mask': torch.ones(1, n, dtype=torch.bool),
        'template_atom_present_mask': torch.ones(1, n, dtype=torch.bool),
        'ref_element': torch.nn.functional.one_hot(torch.full((1, n), 6), 128),
        'atom_to_token': torch.eye(n).unsqueeze(0),
        'residue_index': torch.arange(n).reshape(1, n),
        'asym_id': torch.zeros(1, n, dtype=torch.long),
    }
    cache = IncrementalClash(probe_style_clash_loss, chunk_size=4)
    displacement = torch.nn.Parameter(torch.tensor([0.01, -0.02, 0.03], dtype=dtype))
    for step in range(3):
        active = (torch.arange(n) + step) % 3 == 0
        indices = active.nonzero().flatten().reshape(1, -1, 1).expand(-1, -1, 3)
        # Match the engine: detach earlier crops, then scatter current predictions.
        predicted = baseline[:, active].detach() + displacement
        current = baseline.detach().requires_grad_().scatter(1, indices, predicted)
        expected, _ = probe_style_clash_loss(current, feats, activation='softplus')
        actual, _ = cache(current, feats, active)
        ge, = torch.autograd.grad(expected.sum(), displacement, retain_graph=True)
        ga, = torch.autograd.grad(actual.sum(), displacement)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(ga, ge, rtol=1e-4, atol=2e-4)
        baseline = current.detach()


def test_large_crop_fallback_then_incremental_and_activation_change():
    torch.manual_seed(91)
    n = 20
    xyz = torch.randn(1, n, 3)
    feats = {
        'atom_pad_mask': torch.ones(1, n, dtype=torch.bool),
        'template_atom_present_mask': torch.ones(1, n, dtype=torch.bool),
        'ref_element': torch.full((1, n), 6),
    }
    calls = []
    def reference(*args, **kwargs):
        calls.append(1)
        return probe_style_clash_loss(*args, **kwargs)
    cache = IncrementalClash(reference, chunk_size=4)
    for step, activation in enumerate(['softplus', 'softplus', 'sigmoid']):
        active = torch.arange(n) < (n if step == 0 else 4)
        xyz[:, active] += 0.01
        current = xyz.clone().requires_grad_()
        actual, _ = cache(current, feats, active, activation)
        expected, _ = probe_style_clash_loss(current, feats, activation=activation)
        ga, = torch.autograd.grad(actual.sum(), current, retain_graph=True)
        ge, = torch.autograd.grad(expected.sum(), current)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(ga[:, active], ge[:, active], rtol=1e-5, atol=2e-4)
    assert len(calls) == 2
