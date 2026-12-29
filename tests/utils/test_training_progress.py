import io
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from loguru import logger
from rich.console import Console

from yolox.core import Trainer
from yolox.utils import MeterBuffer, setup_logger
from yolox.utils.training_progress import TrainingProgress


@pytest.fixture(autouse=True)
def terminal_environment(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")


def progress_display(terminal=True, enabled=True):
    output = io.StringIO()
    console = Console(file=output, force_terminal=terminal, width=120, color_system=None)
    return TrainingProgress(console, enabled=enabled), output


def test_terminal_progress_shows_epoch_metrics_and_resumed_iterations():
    progress, output = progress_display()
    progress.prepare(max_epoch=10, max_iter=100, start_epoch=2)
    with progress:
        progress.begin_epoch(3, 10)
        for _ in range(25):
            progress.advance_training()
        progress.update_metrics(
            {"total_loss": 12.7, "iou_loss": 4.6}, lr=7.64e-9,
            iter_time=1.690, data_time=.234, gpu_mb=232, ram_gb=14, input_size=(320, 320),
        )
    assert progress.tasks[0].completed == 225
    assert progress.tasks[1].completed == 25
    assert not progress.live.is_started
    text = output.getvalue()
    for label in ("Training", "Epoch 3/10", "22%", "25%", "225/1000", "25/100",
                  "ETA", "total: 12.700", "iou: 4.600", "7.640e-09", "232 MB", "320×320"):
        assert label in text


def test_epoch_progress_resets_without_losing_overall_progress():
    progress, _ = progress_display()
    progress.prepare(max_epoch=2, max_iter=2)
    progress.begin_epoch(1, 2)
    progress.advance_training()
    progress.advance_training()
    progress.begin_epoch(2, 2)
    assert progress.tasks[0].completed == 2
    assert progress.tasks[1].completed == 0
    progress.advance_training()
    progress.advance_training()
    assert all(task.finished for task in progress.tasks)


def test_validation_reuses_live_display_and_removes_its_task_on_completion_and_interrupt():
    progress, output = progress_display()
    progress.prepare(2, 1)
    with progress:
        assert list(progress.track_validation([1, 2])) == [1, 2]
        assert len(progress.tasks) == 2
        validation = progress.track_validation([1, 2])
        assert next(validation) == 1
        assert len(progress.tasks) == 3
        validation.close()
        assert len(progress.tasks) == 2
        assert progress.live.is_started
    assert "Validation" in output.getvalue()


@pytest.mark.parametrize("terminal,enabled", [(False, True), (True, False)])
def test_non_terminal_and_secondary_workers_have_no_live_display(terminal, enabled):
    progress, output = progress_display(terminal, enabled)
    assert progress.disable
    progress.prepare(1, 1)
    with progress:
        progress.begin_epoch(1, 1)
        progress.advance_training()
    assert output.getvalue() == ""
    assert not progress.live.is_started


@pytest.mark.parametrize("error", [None, RuntimeError("failed step"), KeyboardInterrupt()])
def test_trainer_closes_live_display_on_success_error_and_interrupt(error):
    trainer = Trainer.__new__(Trainer)
    trainer.max_epoch, trainer.max_iter, trainer.start_epoch = 2, 5, 1
    trainer.progress, _ = progress_display()
    trainer.before_train = Mock()
    trainer.train_in_epoch = Mock(side_effect=error)
    trainer.after_train = Mock()
    if error is None:
        trainer.train()
    else:
        with pytest.raises(type(error)):
            trainer.train()
    assert not trainer.progress.live.is_started
    trainer.after_train.assert_called_once()


def test_trainer_updates_progress_each_step_and_logs_final_short_interval(monkeypatch):
    trainer = Trainer.__new__(Trainer)
    trainer.progress = Mock(disable=False)
    trainer.exp = SimpleNamespace(print_interval=10)
    trainer.epoch, trainer.iter, trainer.max_iter, trainer.max_epoch = 0, 0, 3, 2
    trainer.rank, trainer.device, trainer.input_size = 0, "cpu", (64, 64)
    trainer.args = SimpleNamespace(logger="tensorboard")
    trainer.tblogger = Mock()
    trainer.meter = MeterBuffer(window_size=10)
    monkeypatch.setattr("yolox.core.trainer.gpu_mem_usage", lambda device: 0)
    monkeypatch.setattr("yolox.core.trainer.mem_usage", lambda: 1)
    for step in range(3):
        trainer.iter = step
        trainer.meter.update(iter_time=.2, data_time=.1, lr=1e-4, total_loss=2.5)
        trainer.after_iter()
        if step < 2:
            trainer.progress.update_metrics.assert_not_called()
    assert trainer.progress.advance_training.call_count == 3
    trainer.progress.update_metrics.assert_called_once()
    assert trainer.progress.update_metrics.call_args.kwargs["losses"] == {"total_loss": 2.5}
    trainer.tblogger.add_scalar.assert_any_call("train/total_loss", 2.5, 2)


@pytest.mark.parametrize("terminal", [True, False])
def test_rich_logger_keeps_full_file_logs_and_plain_output_when_redirected(
    tmp_path, monkeypatch, terminal,
):
    progress, output = progress_display(terminal)
    # setup_logger redirects these streams; restore them after the test.
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    try:
        setup_logger(tmp_path, filename="train_log.txt", console=progress.console)
        progress.prepare(1, 2)
        with progress:
            logger.info("Starting training")
            logger.bind(console=progress.disable).info("iter: 1/2, total_loss: 12.7")
            logger.bind(console=False).info("Full model and configuration")
            logger.warning("Checkpoint warning")
        console_text = output.getvalue()
        file_text = (tmp_path / "train_log.txt").read_text()
        for message in ("Starting training", "Checkpoint warning"):
            assert message in console_text and message in file_text
        assert "Full model and configuration" not in console_text
        assert "Full model and configuration" in file_text
        assert "iter: 1/2, total_loss: 12.7" in file_text
        assert ("iter: 1/2, total_loss: 12.7" in console_text) is not terminal
        assert "\x1b[" not in file_text
        if not terminal:
            assert "\x1b[" not in console_text
    finally:
        logger.remove()


def test_secondary_worker_does_not_create_console_or_file_logs(tmp_path, monkeypatch):
    _, output = progress_display()
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    try:
        setup_logger(tmp_path, distributed_rank=1, console=Console(file=output))
        logger.info("Secondary worker")
        assert output.getvalue() == ""
        assert not (tmp_path / "log.txt").exists()
    finally:
        logger.remove()
