import pytest
import torch

from CryoNetRefine.model.crop_store import file_backed


def test_default_keeps_cpu_storage(monkeypatch):
    monkeypatch.delenv("CRYONET_CROP_DIR", raising=False)
    tensor = torch.ones(512, 512)
    assert file_backed({"x": tensor}, "batch")["x"] is tensor


def test_private_cache_preserves_views_and_gradients(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setenv("CRYONET_CROP_DIR", str(tmp_path))
    tensor = torch.arange(512 * 512, dtype=torch.float32).reshape(512, 512)
    grad = torch.ones_like(tensor, requires_grad=True)
    values = {"nested": {"x": tensor, "view": tensor.T}, "grad": grad}
    cached = file_backed(values, "features")
    assert not list(tmp_path.iterdir())
    assert cached["grad"] is grad
    x = cached["nested"]["x"]
    assert x.data_ptr() != tensor.data_ptr()
    assert torch.equal(x, tensor)
    x[0, 1] = -1
    assert cached["nested"]["view"][1, 0] == -1
    assert tensor[0, 1] == 1


def test_reject_shared_cache_directory(tmp_path, monkeypatch):
    tmp_path.chmod(0o750)
    monkeypatch.setenv("CRYONET_CROP_DIR", str(tmp_path))
    with pytest.raises(PermissionError, match="private"):
        file_backed({"x": torch.ones(512, 512)}, "batch")
