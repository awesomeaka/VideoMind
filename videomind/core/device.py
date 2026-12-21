"""Select a single permitted physical GPU and verify its UUID."""
import os
import subprocess

ALLOWED = (4, 5, 6, 7)


def gpu_uuid(index):
    if index not in ALLOWED:
        raise ValueError(f"GPU {index} outside allowed set {ALLOWED}")
    value = subprocess.check_output(["nvidia-smi", "-i", str(index),
                                     "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    if not value.startswith("GPU-") or len(value.splitlines()) != 1:
        raise RuntimeError(f"Could not identify physical GPU {index}")
    return value


def bind_gpu(index):
    """Select one physical card by UUID before torch import and fail closed on mismatch."""
    uuid = gpu_uuid(index)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid).removeprefix("GPU-").lower() != uuid[4:].lower():
        raise RuntimeError("Unexpected physical GPU UUID")
    return torch, dict(physical_gpu=index, uuid=uuid, name=props.name)
