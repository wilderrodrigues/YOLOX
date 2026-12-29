"""CPU, CUDA, and Apple MPS device selection."""

from loguru import logger

import torch


def get_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        else:
            name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "gpu":
        name = "cuda"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; install the cuda extra and check the NVIDIA driver")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use an MPS-enabled PyTorch build on a supported Mac")
    return device


def synchronize_device(device):
    """Wait for accelerator work; CPU execution needs no synchronization."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def configure_device(args):
    device = get_device(args.device)
    args.device = device.type
    if device.type in ("cpu", "mps"):
        allowed_counts = (None, 0, 1) if device.type == "cpu" else (None, 1)
        if args.num_machines != 1 or args.devices not in allowed_counts:
            raise ValueError(
                f"{device.type.upper()} execution supports one process; use --devices 1"
            )
        if args.fp16:
            logger.warning("FP16 requires CUDA; using FP32 on {}", device.type.upper())
            args.fp16 = False
        if getattr(args, "occupy", False):
            logger.warning("GPU memory preallocation is disabled on {}", device.type.upper())
            args.occupy = False
        return 1
    count = torch.cuda.device_count() if args.devices is None else args.devices
    if not 1 <= count <= torch.cuda.device_count():
        raise ValueError("--devices must be between 1 and the available CUDA device count")
    return count
