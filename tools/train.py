#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import random
import re
import warnings
from enum import Enum
from types import SimpleNamespace
from typing import Annotated
import typer
from loguru import logger
from typer.core import TyperCommand

import torch
import torch.backends.cudnn as cudnn

from yolox.core import launch
from yolox.exp import Exp, check_exp_value, get_exp
from yolox.utils import configure_device, configure_module, configure_nccl, configure_omp


class Device(str, Enum):
    auto = "auto"
    cpu = "cpu"
    cuda = "cuda"
    mps = "mps"


def takes_separate_value(token, value_options):
    if token in value_options:
        return True
    if token.startswith("--") or "=" in token:
        return False
    # Short flags can be clustered: -ob 8 means -o -b 8, whereas -ob8 is complete.
    for index, character in enumerate(token[1:], 1):
        if "-" + character in value_options:
            return index == len(token) - 1
    return False


class TrainingCommand(TyperCommand):
    """Normalize optional --cache values before Typer parses the command."""

    def parse_args(self, ctx, args):
        args = list(args)
        value_options = {flag for param in self.params if getattr(param, "is_flag", None) is False
                         for flag in param.opts}
        index = 0
        while index < len(args):
            token = args[index]
            if token == "--" or not token.startswith("-"):
                break
            following = args[index + 1] if index + 1 < len(args) else None
            next_is_option = following is not None and following.startswith("-") and (
                following != "-" and re.fullmatch(r"-\d+|-\d*\.\d+", following) is None
            )
            if token == "--cache":
                if following is None or next_is_option:
                    args[index] = "--cache=ram"
                    index += 1
                else:
                    index += 2
            elif takes_separate_value(token, value_options):
                if next_is_option:
                    raise typer.BadParameter("Requires an argument.", param_hint=token)
                index += 2
            else:
                index += 1
        return super().parse_args(ctx, args)


app = typer.Typer(
    help="Train YOLOX with optional experiment KEY VALUE overrides.",
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"], "allow_interspersed_args": False},
)


def training_arguments(ctx: typer.Context) -> SimpleNamespace:
    """Prepare plain, picklable trainer options from Typer's validated values."""
    args = SimpleNamespace(**ctx.params)
    args.device = Device(args.device).value
    args.opts = args.opts or []
    if len(args.opts) % 2:
        raise typer.BadParameter("Experiment overrides must be KEY VALUE pairs, e.g. act walu.")
    return args


@logger.catch
def main(exp: Exp, args):
    if exp.seed is not None:
        random.seed(exp.seed)
        torch.manual_seed(exp.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed training. This will turn on the CUDNN deterministic setting, "
            "which can slow down your training considerably! You may see unexpected behavior "
            "when restarting from checkpoints."
        )

    # set environment variables for distributed training
    if args.device == "cuda":
        configure_nccl()
    configure_omp()
    cudnn.benchmark = args.device == "cuda"

    trainer = exp.get_trainer(args)
    trainer.train()


def run_training(args):
    configure_module()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)
    check_exp_value(exp)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    num_gpu = configure_device(args)

    if args.cache is not None:
        exp.dataset = exp.get_dataset(cache=True, cache_type=args.cache)

    dist_url = "auto" if args.dist_url is None else args.dist_url
    launch(
        main,
        num_gpu,
        args.num_machines,
        args.machine_rank,
        backend=args.dist_backend,
        dist_url=dist_url,
        args=(exp, args),
    )


@app.command(cls=TrainingCommand)
def cli(
    ctx: typer.Context,
    experiment_name: Annotated[str | None, typer.Option(
        "-expn", "--experiment-name", help="Output experiment name.",
        rich_help_panel="Experiment",
    )] = None,
    name: Annotated[str | None, typer.Option(
        "-n", "--name", help="Model name, such as yolox-s.", rich_help_panel="Experiment",
    )] = None,
    device: Annotated[Device, typer.Option(
        "--device", help="Training device; auto selects CUDA, then MPS, then CPU.",
        rich_help_panel="Training",
    )] = Device.auto,
    dist_backend: Annotated[str, typer.Option(
        "--dist-backend", help="Distributed backend.", rich_help_panel="Distributed",
    )] = "nccl",
    dist_url: Annotated[str | None, typer.Option(
        "--dist-url", help="URL used to set up distributed training.",
        rich_help_panel="Distributed",
    )] = None,
    batch_size: Annotated[int, typer.Option(
        "-b", "--batch-size", help="Total training batch size.", rich_help_panel="Training",
    )] = 64,
    devices: Annotated[int | None, typer.Option(
        "-d", "--devices", help="Number of GPUs; defaults to all available GPUs.",
        rich_help_panel="Training",
    )] = None,
    exp_file: Annotated[str | None, typer.Option(
        "-f", "--exp_file", help="Path to the experiment definition file.",
        rich_help_panel="Experiment",
    )] = None,
    resume: Annotated[bool, typer.Option(
        "--resume", help="Resume training.", rich_help_panel="Checkpoint",
    )] = False,
    ckpt: Annotated[str | None, typer.Option(
        "-c", "--ckpt", help="Checkpoint file.", rich_help_panel="Checkpoint",
    )] = None,
    start_epoch: Annotated[int | None, typer.Option(
        "-e", "--start_epoch", help="Starting epoch when resuming training.",
        rich_help_panel="Checkpoint",
    )] = None,
    num_machines: Annotated[int, typer.Option(
        "--num_machines", help="Number of training machines.", rich_help_panel="Distributed",
    )] = 1,
    machine_rank: Annotated[int, typer.Option(
        "--machine_rank", help="Rank of this machine.", rich_help_panel="Distributed",
    )] = 0,
    fp16: Annotated[bool, typer.Option(
        "--fp16", help="Enable mixed-precision training on CUDA.", rich_help_panel="Training",
    )] = False,
    cache: Annotated[str | None, typer.Option(
        "--cache", metavar="[MODE]", help="Cache images in ram/disk; bare --cache uses ram.",
        rich_help_panel="Performance and logging",
    )] = None,
    occupy: Annotated[bool, typer.Option(
        "-o", "--occupy", help="Preallocate GPU memory before training.",
        rich_help_panel="Performance and logging",
    )] = False,
    logger: Annotated[str, typer.Option(
        "-l", "--logger", help="Metrics logger: tensorboard, mlflow, or wandb.",
        rich_help_panel="Performance and logging",
    )] = "tensorboard",
    opts: Annotated[list[str] | None, typer.Argument(
        metavar="KEY VALUE", help="Experiment overrides, for example: act walu max_epoch 300.",
        rich_help_panel="Experiment overrides",
    )] = None,
):
    """Train a model. Put all training options before experiment KEY VALUE pairs."""
    args = training_arguments(ctx)
    try:
        run_training(args)
    except (ValueError, AssertionError) as error:
        raise typer.BadParameter(str(error)) from error


if __name__ == "__main__":
    app()
