"""Rich terminal progress for the main training worker."""

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn
)
from rich.text import Text


class TrainingProgress(Progress):
    def __init__(self, console, enabled=True):
        self.metrics = Text("Waiting for the first metrics update…", style="dim")
        self.details = Text()
        super().__init__(
            SpinnerColumn("dots", finished_text="[green]✓"),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(), TaskProgressColumn(), MofNCompleteColumn(),
            TimeElapsedColumn(), TextColumn("ETA"), TimeRemainingColumn(),
            console=console,
            disable=not enabled or not console.is_terminal or console.is_dumb_terminal,
            refresh_per_second=4,
        )

    def prepare(self, max_epoch, max_iter, start_epoch=0):
        self.training_task = self.add_task(
            "Training", total=max_epoch * max_iter, completed=start_epoch * max_iter,
        )
        self.epoch_task = self.add_task("Epoch", total=max_iter)

    def begin_epoch(self, epoch, max_epoch):
        self.reset(self.epoch_task, description=f"Epoch {epoch}/{max_epoch}")

    def advance_training(self):
        if not self.disable:
            self.advance(self.training_task)
            self.advance(self.epoch_task)

    def track_validation(self, loader):
        if self.disable:
            yield from loader
            return
        task = self.add_task("Validation", total=len(loader))
        try:
            yield from self.track(loader, task_id=task)
        finally:
            self.remove_task(task)

    def update_metrics(self, losses, lr, iter_time, data_time, gpu_mb, ram_gb, input_size):
        if self.disable:
            return
        self.metrics = Text("  ").join(
            Text(f"{name.removesuffix('_loss')}: {value:.3f}")
            for name, value in losses.items()
        )
        self.details = Text(
            f"lr: {lr:.3e}  GPU: {gpu_mb:.0f} MB  RAM: {ram_gb:.1f} GB  "
            f"image: {input_size[0]}×{input_size[1]}  "
            f"iter: {iter_time:.3f}s  data: {data_time:.3f}s",
            style="dim",
        )

    def get_renderables(self):
        yield from super().get_renderables()
        yield self.metrics
        yield self.details
