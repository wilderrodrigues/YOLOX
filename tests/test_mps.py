from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from typer.testing import CliRunner

import torch

from yolox.data import DataPrefetcher
from yolox.exp import get_exp
from yolox.models.network_blocks import SineReLUWaLU, WaLU
from yolox.utils import configure_device, get_device, gpu_mem_usage, synchronize_device

from tools import train
from tools.demo import Predictor

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is not available"
)


@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_auto_device_priority(cuda, mps, expected):
    with patch("torch.cuda.is_available", return_value=cuda), \
            patch("torch.backends.mps.is_available", return_value=mps):
        assert get_device("auto").type == expected


def test_requested_unavailable_mps_has_clear_error():
    with patch("torch.backends.mps.is_available", return_value=False):
        with pytest.raises(ValueError, match="MPS is unavailable"):
            get_device("mps")


def test_mps_uses_one_process_fp32_and_no_cuda_memory_preallocation():
    args = SimpleNamespace(device="mps", num_machines=1, devices=None, fp16=True, occupy=True)
    with patch("torch.backends.mps.is_available", return_value=True), \
            patch("torch.cuda.device_count", side_effect=AssertionError("unexpected CUDA call")):
        assert configure_device(args) == 1
    assert args.device == "mps"
    assert not args.fp16 and not args.occupy


@pytest.mark.parametrize("devices,num_machines", [(2, 1), (0, 1), (1, 2)])
def test_mps_rejects_multiple_workers(devices, num_machines):
    args = SimpleNamespace(device="mps", num_machines=num_machines, devices=devices,
                           fp16=False, occupy=False)
    with patch("torch.backends.mps.is_available", return_value=True):
        with pytest.raises(ValueError, match="MPS execution supports one process"):
            configure_device(args)


def test_mps_memory_reporting_and_synchronization_do_not_use_cuda():
    with patch("torch.backends.mps.is_available", return_value=True), \
            patch("torch.mps.current_allocated_memory", return_value=8 * 2**20), \
            patch("torch.mps.synchronize") as mps_sync, \
            patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected CUDA call")):
        assert gpu_mem_usage("mps") == 8
        assert gpu_mem_usage("cpu") == 0
        synchronize_device("mps")
        mps_sync.assert_called_once()
        synchronize_device("cpu")
        mps_sync.assert_called_once()


def test_train_cli_launches_mps_with_normalized_arguments(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(train, "launch", launch)
    monkeypatch.setattr(train, "configure_module", Mock())
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    result = CliRunner().invoke(train.app, [
        "-n", "yolox-s", "--device", "mps", "--fp16", "-o", "-b", "2", "act", "walu",
    ])
    assert result.exit_code == 0, result.output
    assert launch.call_args.args == (train.main, 1, 1, 0)
    exp, args = launch.call_args.kwargs["args"]
    assert args.device == "mps" and not args.fp16 and not args.occupy
    assert exp.act == "walu"
    assert train.make_parser().parse_args(["--device", "mps"]).device == "mps"


@requires_mps
def test_mps_prefetcher_moves_data_without_cuda_streams():
    with patch("torch.cuda.Stream", side_effect=AssertionError("unexpected CUDA stream")):
        loader = [(torch.ones(2, 3, 8, 8), torch.zeros(2, 1, 5), None, None)]
        prefetcher = DataPrefetcher(loader, device="mps")
        images, labels = prefetcher.next()
        assert images.device.type == labels.device.type == "mps"
        assert prefetcher.stream is None
        assert prefetcher.next() == (None, None)


@requires_mps
@pytest.mark.parametrize("activation", ["silu", "relu", "sinerelu", "walu", "sinerelu_walu"])
def test_yolox_s_mps_optimizer_step_and_inference(activation):
    torch.manual_seed(0)
    exp = get_exp(exp_name="yolox-s")
    exp.act = activation
    exp.num_classes = 3
    model = exp.get_model()
    images = torch.randn(2, 3, 64, 64)
    targets = torch.tensor([[[0., 32., 32., 16., 16.]], [[1., 20., 20., 12., 12.]]])
    # Populate CPU grids first; moving the model must also handle cached grids.
    with torch.no_grad():
        model(images, targets)
    model.to("mps")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.00001)
    images, targets = images.to("mps"), targets.to("mps")
    loss = model(images, targets)["total_loss"]
    assert loss.device.type == "mps" and torch.isfinite(loss)
    loss.backward()
    before = next(model.parameters()).detach().clone()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    optimizer.step()
    assert not torch.equal(before, next(model.parameters()))
    assert all(grid.device.type == "mps" for grid in model.head.grids)
    model.eval()
    with torch.no_grad():
        predictions = model(images)
    assert predictions.shape == (2, 84, 8)
    assert predictions.device.type == "mps"
    assert torch.isfinite(predictions).all()


@requires_mps
def test_mps_surrogate_backward_matches_walu_reference():
    x = torch.tensor([[-6., -2., 1., 9.]], device="mps", requires_grad=True)
    upstream = torch.tensor([[2., -3., 4., -5.]], device="mps")
    actual, = torch.autograd.grad(SineReLUWaLU()(x), x, upstream)
    reference, = torch.autograd.grad(WaLU()(x), x, upstream)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual.cpu(), torch.tensor([[1., -2., 1.5, -2.5]]))


@requires_mps
@pytest.mark.parametrize("all_background", [False, True])
def test_mps_training_handles_images_without_objects(all_background):
    exp = get_exp(exp_name="yolox-s")
    exp.num_classes = 3
    model = exp.get_model().to("mps")
    targets = torch.zeros(2, 1, 5, device="mps")
    if not all_background:
        targets[0, 0] = torch.tensor([0., 32., 32., 16., 16.], device="mps")
    loss = model(torch.randn(2, 3, 64, 64, device="mps"), targets)["total_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.grad is not None)


@requires_mps
def test_mps_demo_predictor_inference_and_native_nms():
    import numpy as np

    exp = get_exp(exp_name="yolox-s")
    exp.num_classes = 3
    exp.test_size = (64, 64)
    exp.test_conf = 0.0  # Exercise NMS rather than returning an empty prediction.
    model = exp.get_model().to("mps").eval()
    predictor = Predictor(model, exp, device="mps")
    outputs, _ = predictor.inference(np.zeros((64, 64, 3), dtype=np.uint8))
    assert outputs[0] is not None
    assert outputs[0].device.type == "mps"
    assert torch.isfinite(outputs[0]).all()
