"""Selection must fail explicitly rather than silently moving NPU jobs to CPU."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from CryoNetRefine import accelerator


def test_default_still_uses_cuda_or_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert accelerator.select_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert accelerator.select_device() == "cpu"
    with pytest.raises(ValueError, match="insufficient"):
        accelerator.select_device(count=2)


def test_npu_is_explicit_and_initializes_full_precision(monkeypatch):
    api = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2,
        set_compile_mode=Mock(), config=SimpleNamespace(),
        matmul=SimpleNamespace(), conv=SimpleNamespace())
    monkeypatch.setattr(torch, "npu", api, raising=False)
    monkeypatch.setattr(accelerator.importlib, "import_module", lambda name: api)
    assert accelerator.select_device(npu=True, count=2) == "npu:0"
    api.set_compile_mode.assert_called_once_with(jit_compile=False)
    assert api.matmul.allow_hf32 is False
    assert api.conv.allow_hf32 is False
    assert api.config.allow_internal_format is False
    with pytest.raises(ValueError, match="insufficient"):
        accelerator.select_device(npu=True, count=3)


def test_missing_npu_runtime_is_actionable(monkeypatch):
    def missing(name):
        raise ImportError("libhccl.so")
    monkeypatch.setattr(accelerator.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="CANN"):
        accelerator.select_device(npu=True)


def test_no_npu_does_not_fall_back(monkeypatch):
    api = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setattr(torch, "npu", api, raising=False)
    monkeypatch.setattr(accelerator.importlib, "import_module", lambda name: api)
    with pytest.raises(RuntimeError, match="no Ascend NPU"):
        accelerator.select_device(npu=True)
