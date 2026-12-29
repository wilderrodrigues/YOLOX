#!/usr/bin/env python3
"""Compare activation backward passes and synthetic YOLOX-S training steps."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

from yolox.exp import get_exp
from yolox.models.network_blocks import get_activation
from yolox.utils import get_device, synchronize_device


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("-b", "--batch-size", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 800])
    parser.add_argument(
        "--activations", nargs="+", default=["relu", "sinerelu", "walu", "sinerelu_walu"],
        choices=("relu", "silu", "sinerelu", "walu", "sinerelu_walu"),
    )
    parser.add_argument("--scope", choices=("activation", "model", "all"), default="all")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file")
    return parser


def measure_step(step, args, device):
    """Time warmed-up steps, synchronizing the accelerator around the measured loop."""
    synchronize_device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(args.iterations):
        loss = step()
    synchronize_device(device)
    elapsed = time.perf_counter() - start
    result = {
        "status": "ok",
        "step_ms": 1000 * elapsed / args.iterations,
        "images_per_second": args.batch_size * args.iterations / elapsed,
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
    }
    if device.type == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    elif device.type == "mps":
        # MPS exposes current tensor/driver allocations, not CUDA-style peak statistics.
        result["current_allocated_mib"] = torch.mps.current_allocated_memory() / 2**20
        result["driver_allocated_mib"] = torch.mps.driver_allocated_memory() / 2**20
    if loss is not None:
        finite = torch.isfinite(loss).item()
        result["final_loss"] = float(loss) if finite else None
        if not finite:
            result["status"] = "nonfinite_loss"
    return result


def benchmark_activation(args, device, name, size):
    activation = get_activation(name, inplace=False).to(device)
    dtype = torch.float16 if args.fp16 else torch.float32
    # YOLOX-S stem output: 32 channels at half the input image resolution.
    x = torch.randn(args.batch_size, 32, size // 2, size // 2, device=device, dtype=dtype)
    x.requires_grad_()
    grad_output = torch.randn_like(x)

    def step():
        x.grad = None
        with torch.autocast(device.type, enabled=args.fp16):
            output = activation(x)
        output.backward(grad_output)

    for _ in range(args.warmup):
        step()
    result = measure_step(step, args, device)
    if not torch.isfinite(x.grad).all().item():
        result["status"] = "nonfinite_gradients"
    return result


def benchmark_model(args, device, name, size):
    exp = get_exp(exp_name="yolox-s")
    exp.merge(["act", name])
    model = exp.get_model().to(device).train()
    optimizer = exp.get_optimizer(args.batch_size)
    # Use the steady training LR rather than the experiment's zero warmup LR.
    for group in optimizer.param_groups:
        group["lr"] = exp.basic_lr_per_img * args.batch_size
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    dtype = torch.float16 if args.fp16 else torch.float32
    images = torch.randn(args.batch_size, 3, size, size, device=device, dtype=dtype)
    # One synthetic ground-truth box per image; this is not a COCO accuracy test.
    targets = torch.zeros(args.batch_size, 1, 5, device=device)
    targets[:, 0, 0] = torch.arange(args.batch_size, device=device) % exp.num_classes
    targets[:, 0, 1:3] = size / 2
    targets[:, 0, 3:5] = size / 4
    optimizer_steps = 0

    def count_optimizer_step(optimizer, positional_args, keyword_args):
        nonlocal optimizer_steps
        optimizer_steps += 1

    optimizer.register_step_post_hook(count_optimizer_step)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=args.fp16):
            loss = model(images, targets)["total_loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    optimizer_steps = 0
    result = measure_step(step, args, device)
    result["optimizer_steps"] = optimizer_steps
    result["grad_scale"] = scaler.get_scale()
    finite_parameters = torch.stack([
        torch.isfinite(parameter).all() for parameter in model.parameters()
    ]).all().item()
    finite_gradients = torch.stack([
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters() if parameter.grad is not None
    ]).all().item()
    if not finite_parameters:
        result["status"] = "nonfinite_parameters"
    elif not finite_gradients:
        result["status"] = "nonfinite_gradients"
    elif optimizer_steps != args.iterations and result["status"] == "ok":
        result["status"] = "skipped_optimizer_steps"
    return result


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.batch_size < 1 or args.iterations < 1 or args.warmup < 0:
        parser.error("batch size and iterations must be positive; warmup must be nonnegative")
    if any(size < 64 or size % 32 for size in args.sizes):
        parser.error("image sizes must be multiples of 32 and at least 64")
    device = get_device(args.device)
    if args.fp16 and device.type != "cuda":
        parser.error("--fp16 requires CUDA; use FP32 for CPU or MPS benchmarks")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    report = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda"
        else ("Apple MPS" if device.type == "mps" else "CPU"),
        "model": "yolox-s",
        "batch_size": args.batch_size,
        "fp16": args.fp16,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "seed": args.seed,
        "synthetic_data": True,
        "results": [],
    }
    scopes = ("activation", "model") if args.scope == "all" else (args.scope,)
    for size in args.sizes:
        for name in args.activations:
            for scope in scopes:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()
                torch.manual_seed(args.seed)
                benchmark = benchmark_activation if scope == "activation" else benchmark_model
                print(f"Benchmarking {name}: {scope}, {size}x{size}", file=sys.stderr, flush=True)
                try:
                    result = benchmark(args, device, name, size)
                except torch.cuda.OutOfMemoryError:
                    result = {"status": "out_of_memory"}
                except RuntimeError as error:
                    if device.type != "mps" or "MPS backend out of memory" not in str(error):
                        raise
                    result = {"status": "out_of_memory"}
                result.update(activation=name, scope=scope, image_size=size)
                report["results"].append(result)
                # Preserve completed measurements if a later case is interrupted.
                if args.output is not None:
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
