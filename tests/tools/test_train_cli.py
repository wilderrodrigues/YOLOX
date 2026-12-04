import pickle
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from typer.testing import CliRunner

from tools import train
from tools.visualize_assign import assign_vis_parser

runner = CliRunner()
DEFAULTS = dict(
    experiment_name=None, name=None, device="auto", dist_backend="nccl", dist_url=None,
    batch_size=64, devices=None, exp_file=None, resume=False, ckpt=None, start_epoch=None,
    num_machines=1, machine_rank=0, fp16=False, cache=None, occupy=False,
    logger="tensorboard", opts=[],
)


@pytest.mark.parametrize("argv,overrides", [
    ([], {}),
    (["-n", "yolox-s"], {"name": "yolox-s"}),
    (["--cache"], {"cache": "ram"}),
    (["--cache", "ram"], {"cache": "ram"}),
    (["--cache", "disk"], {"cache": "disk"}),
    (["--cache=disk"], {"cache": "disk"}),
    (["--cache", "--fp16", "act", "walu"],
     {"cache": "ram", "fp16": True, "opts": ["act", "walu"]}),
    (["-n", "yolox-s", "--cache"], {"name": "yolox-s", "cache": "ram"}),
    (["-b8", "-d1", "-nyolox-s", "--cache"],
     {"batch_size": 8, "devices": 1, "name": "yolox-s", "cache": "ram"}),
    (["--name=yolox-s", "--batch-size=8", "act", "sinerelu"],
     {"name": "yolox-s", "batch_size": 8, "opts": ["act", "sinerelu"]}),
    (["act", "walu", "--cache", "disk"], {"opts": ["act", "walu", "--cache", "disk"]}),
    (["act", "walu", "--fp16", "true"], {"opts": ["act", "walu", "--fp16", "true"]}),
    (["seed", "-1", "data_dir", "/data/folder with spaces"],
     {"opts": ["seed", "-1", "data_dir", "/data/folder with spaces"]}),
    (["--cache", "-1"], {"cache": "-1"}),
    (["-ob", "8", "--cache"], {"occupy": True, "batch_size": 8, "cache": "ram"}),
    (["-l", "wandb", "wandb-project", "activation-study", "wandb-name", "walu"],
     {"logger": "wandb", "opts": ["wandb-project", "activation-study", "wandb-name", "walu"]}),
])
def test_cli_and_legacy_parser_keep_defaults_and_override_tokens(monkeypatch, argv, overrides):
    captured = []
    monkeypatch.setattr(train, "run_training", captured.append)
    result = runner.invoke(train.app, argv)
    assert result.exit_code == 0, result.output
    expected = {**DEFAULTS, **overrides}
    args, = captured
    assert vars(args) == expected
    assert vars(train.make_parser().parse_args(argv)) == expected
    # Only ordinary values travel to distributed worker processes, not the Typer context.
    assert vars(pickle.loads(pickle.dumps(args))) == expected


def test_all_short_flags_and_distributed_settings_are_preserved(monkeypatch):
    captured = []
    monkeypatch.setattr(train, "run_training", captured.append)
    argv = [
        "-expn", "experiment", "-n", "yolox-s", "--device", "cuda",
        "--dist-backend", "gloo", "--dist-url", "tcp://localhost:9000",
        "-b", "8", "-d", "2", "-f", "experiment.py", "--resume", "-c", "checkpoint.pth",
        "-e", "42", "--num_machines", "3", "--machine_rank", "1", "--fp16",
        "--cache", "disk", "-o", "-l", "wandb", "act", "sinerelu_walu",
    ]
    expected = dict(
        experiment_name="experiment", name="yolox-s", device="cuda", dist_backend="gloo",
        dist_url="tcp://localhost:9000", batch_size=8, devices=2, exp_file="experiment.py",
        resume=True, ckpt="checkpoint.pth", start_epoch=42, num_machines=3, machine_rank=1,
        fp16=True, cache="disk", occupy=True, logger="wandb", opts=["act", "sinerelu_walu"],
    )
    result = runner.invoke(train.app, argv)
    assert result.exit_code == 0, result.output
    assert vars(captured[0]) == expected
    assert vars(train.make_parser().parse_args(argv)) == expected


def test_long_aliases_and_underscore_spellings_are_preserved(monkeypatch):
    captured = []
    monkeypatch.setattr(train, "run_training", captured.append)
    argv = [
        "--experiment-name", "long", "--name", "yolox-s", "--device", "cpu",
        "--batch-size", "4", "--devices", "1", "--exp_file", "exp.py", "--resume",
        "--ckpt", "last.pth", "--start_epoch", "3", "--occupy", "--logger", "mlflow",
    ]
    expected = {**DEFAULTS, "experiment_name": "long", "name": "yolox-s", "device": "cpu",
                "batch_size": 4, "devices": 1, "exp_file": "exp.py", "resume": True,
                "ckpt": "last.pth", "start_epoch": 3, "occupy": True, "logger": "mlflow"}
    result = runner.invoke(train.app, argv)
    assert result.exit_code == 0, result.output
    assert vars(captured[0]) == expected
    assert vars(train.make_parser().parse_args(argv)) == expected


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_rich_help_has_all_original_flags_without_starting_training(monkeypatch, flag):
    configure, run = Mock(), Mock()
    monkeypatch.setattr(train, "configure_module", configure)
    monkeypatch.setattr(train, "run_training", run)
    result = runner.invoke(train.app, [flag], terminal_width=120)
    assert result.exit_code == 0, result.output
    for option in (
        "--experiment-name", "-expn", "--name", "-n", "--device", "--dist-backend",
        "--dist-url", "--batch-size", "-b", "--devices", "-d", "--exp_file", "-f",
        "--resume", "--ckpt", "-c", "--start_epoch", "-e", "--num_machines",
        "--machine_rank", "--fp16", "--cache", "--occupy", "-o", "--logger", "-l",
    ):
        assert option in result.output
    for panel in ("Experiment", "Training", "Distributed", "Checkpoint", "Performance and logging"):
        assert panel in result.output
    assert "KEY VALUE" in result.output
    configure.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("argv", [
    ["--unknown"], ["--batch-size", "nope"], ["--devices", "nope"], ["--device", "invalid"],
    ["--name"], ["--name", "--resume"], ["--ckpt", "--fp16"], ["act"],
    ["--cache", "act", "walu"],
])
def test_invalid_cli_arguments_fail_before_training(monkeypatch, argv):
    run = Mock()
    monkeypatch.setattr(train, "run_training", run)
    result = runner.invoke(train.app, argv)
    assert result.exit_code == 2, result.output
    assert "Error" in result.output
    run.assert_not_called()


def test_existing_assignment_visualizer_can_still_extend_the_parser():
    args = assign_vis_parser().parse_args([
        "-n", "yolox-s", "--max-batch", "3", "--cache", "--fp16", "act", "walu",
    ])
    assert args.max_batch == 3
    assert args.cache == "ram"
    assert args.fp16
    assert args.opts == ["act", "walu"]


def test_cpu_launch_receives_real_experiment_overrides(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(train, "launch", launch)
    monkeypatch.setattr(train, "configure_module", Mock())
    result = runner.invoke(train.app, [
        "-n", "yolox-s", "--device", "cpu", "-b", "2",
        "act", "sinerelu_walu", "num_classes", "10",
    ])
    assert result.exit_code == 0, result.output
    launch.assert_called_once()
    assert launch.call_args.args == (train.main, 1, 1, 0)
    assert launch.call_args.kwargs["backend"] == "nccl"
    assert launch.call_args.kwargs["dist_url"] == "auto"
    exp, args = launch.call_args.kwargs["args"]
    assert exp.act == "sinerelu_walu"
    assert exp.num_classes == 10
    assert args.experiment_name == exp.exp_name
    assert args.device == "cpu"
    assert args.batch_size == 2


def test_bare_cache_prepares_ram_dataset_before_launch(monkeypatch):
    exp = SimpleNamespace(exp_name="cached", input_size=(640, 640), merge=Mock(),
                          get_dataset=Mock(return_value=object()))
    launch = Mock()
    monkeypatch.setattr(train, "get_exp", Mock(return_value=exp))
    monkeypatch.setattr(train, "launch", launch)
    monkeypatch.setattr(train, "configure_module", Mock())
    result = runner.invoke(train.app, ["-n", "yolox-s", "--cache", "--device", "cpu"])
    assert result.exit_code == 0, result.output
    exp.get_dataset.assert_called_once_with(cache=True, cache_type="ram")
    assert exp.dataset is exp.get_dataset.return_value
    assert launch.call_args.kwargs["args"][1].cache == "ram"


def test_distributed_options_reach_launch_without_starting_workers(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(train, "launch", launch)
    monkeypatch.setattr(train, "configure_module", Mock())
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 4)
    result = runner.invoke(train.app, [
        "-n", "yolox-s", "--device", "cuda", "-d", "2", "--num_machines", "3",
        "--machine_rank", "1", "--dist-backend", "gloo", "--dist-url", "tcp://localhost:9000",
        "--fp16", "act", "walu",
    ])
    assert result.exit_code == 0, result.output
    assert launch.call_args.args == (train.main, 2, 3, 1)
    assert launch.call_args.kwargs["backend"] == "gloo"
    assert launch.call_args.kwargs["dist_url"] == "tcp://localhost:9000"
    exp, args = launch.call_args.kwargs["args"]
    assert exp.act == "walu" and args.fp16


def test_unavailable_cuda_has_a_rich_cli_error(monkeypatch):
    monkeypatch.setattr(train, "configure_module", Mock())
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    launch = Mock()
    monkeypatch.setattr(train, "launch", launch)
    result = runner.invoke(train.app, ["-n", "yolox-s", "--device", "cuda"])
    assert result.exit_code == 2
    assert "CUDA is unavailable" in result.output
    launch.assert_not_called()
