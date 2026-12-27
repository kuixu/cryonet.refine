"""Explicit accelerator selection; CUDA remains the default backend."""
import importlib


def initialize_npu():
    import torch

    try:
        importlib.import_module("torch_npu")
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError(
            "--npu requires a compatible torch_npu installation and the Ascend "
            "CANN environment (source its set_env.sh before running)."
        ) from exc
    if not torch.npu.is_available():
        raise RuntimeError("--npu was requested, but no Ascend NPU is available.")
    # Keep network computation in float32, without HF32 substitutions.
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    return torch.npu


def device_api(device):
    import torch

    kind = torch.device(device).type
    if kind == "cpu":
        return None
    if kind == "npu":
        return torch.npu
    if kind == "cuda":
        return torch.cuda
    raise ValueError(f"Unsupported refinement device: {kind}")


def select_device(npu=False, count=1):
    import torch

    if count < 1:
        raise ValueError("Accelerator count must be positive")
    if npu:
        api = initialize_npu()
        device = "npu:0"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        api = device_api(device)
    if count > 1 and (api is None or count > api.device_count()):
        raise ValueError(f"Requested {count} accelerators, but insufficient {device} devices are visible")
    return device
