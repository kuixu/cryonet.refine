"""Back large CPU tensor caches by reclaimable, job-private NVMe pages."""
import os
from pathlib import Path
import tempfile
import torch


def file_backed(values, label):
    root = os.environ.get("CRYONET_CROP_DIR")
    if not root:
        return values
    directory = Path(root)
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise PermissionError("Tensor cache must be private")
    slots = []

    def visit(data):
        for key, value in data.items():
            if isinstance(value, dict):
                visit(value)
            elif (torch.is_tensor(value) and value.device.type == "cpu"
                  and value.layout == torch.strided and not value.requires_grad
                  and value.untyped_storage().nbytes() >= 1024 ** 2):
                slots.append((data, key))

    visit(values)
    if not slots:
        return values
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".pt") as tmp:
        torch.save([d[k] for d, k in slots], tmp.name)
        size = os.stat(tmp.name).st_size
        mapped = torch.load(tmp.name, weights_only=True, mmap=True, map_location="cpu")
        for (data, key), tensor in zip(slots, mapped, strict=True):
            data[key] = tensor
        # Linux keeps the file alive only as long as its mappings exist.
    print(f"NVMe cache {label}: {len(slots)} tensors, {size / 2**30:.3f} GiB", flush=True)
    return values
