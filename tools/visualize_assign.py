#!/usr/bin/env python3
# Copyright (c) Megvii, Inc. and its affiliates.

import os
import random
import sys
import time
import warnings
from inspect import Parameter, signature
from typing import Annotated
import typer
from loguru import logger

import torch
import torch.backends.cudnn as cudnn

from yolox.core import Trainer
from yolox.exp import Exp, get_exp
from yolox.tools.train import TrainingCommand
from yolox.tools.train import cli as training_cli
from yolox.tools.train import training_arguments
from yolox.utils import configure_device, configure_module, configure_omp

app = typer.Typer(
    help="Visualize YOLOX label assignments using the training options.",
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"], "allow_interspersed_args": False},
)


class AssignVisualizer(Trainer):

    def __init__(self, exp: Exp, args):
        super().__init__(exp, args)
        self.batch_cnt = 0
        self.vis_dir = os.path.join(self.file_name, "vis")
        os.makedirs(self.vis_dir, exist_ok=True)

    def train_one_iter(self):
        iter_start_time = time.time()

        inps, targets = self.prefetcher.next()
        inps = inps.to(self.data_type)
        targets = targets.to(self.data_type)
        targets.requires_grad = False
        inps, targets = self.exp.preprocess(inps, targets, self.input_size)
        data_end_time = time.time()

        with torch.amp.autocast(self.device.type, enabled=self.amp_training):
            path_prefix = os.path.join(self.vis_dir, f"assign_vis_{self.batch_cnt}_")
            self.model.visualize(inps, targets, path_prefix)

        if self.use_model_ema:
            self.ema_model.update(self.model)

        iter_end_time = time.time()
        self.meter.update(
            iter_time=iter_end_time - iter_start_time,
            data_time=data_end_time - iter_start_time,
        )
        self.batch_cnt += 1
        if self.batch_cnt >= self.args.max_batch:
            sys.exit(0)

    def after_train(self):
        logger.info("Finish visualize assignment, exit...")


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
    configure_omp()
    cudnn.benchmark = args.device == "cuda"

    visualizer = AssignVisualizer(exp, args)
    visualizer.train()


def run_visualization(args):
    configure_module()
    configure_device(args)
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    main(exp, args)


@app.command(cls=TrainingCommand)
def cli(
    ctx: typer.Context,
    max_batch: Annotated[int, typer.Option(
        "--max-batch", help="Maximum number of image batches to visualize.",
        rich_help_panel="Visualization",
    )] = 1,
    **training_options,
):
    """Put all options before experiment KEY VALUE pairs."""
    args = training_arguments(ctx)
    try:
        run_visualization(args)
    except (ValueError, AssertionError) as error:
        raise typer.BadParameter(str(error)) from error


# Reuse the training command's typed options, with --max-batch added above.
cli.__signature__ = signature(cli).replace(parameters=[
    param for param in signature(cli).parameters.values() if param.kind != Parameter.VAR_KEYWORD
] + [
    param for name, param in signature(training_cli).parameters.items() if name != "ctx"
])


if __name__ == "__main__":
    app()
