import pytest

import torch

from yolox.exp import get_exp


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is not available",
    )),
])
def test_training_box_decode_preserves_finite_sizes_above_fp16_range(device):
    head = get_exp(exp_name="yolox-s").get_model().head
    raw = torch.zeros(1, 5 + head.num_classes, 1, 1, device=device, dtype=torch.float16)
    raw[:, 2:4] = 8
    raw.requires_grad_()

    with torch.autocast(device, dtype=torch.float16):
        decoded, _ = head.get_output_and_grid(raw, 0, stride=32)

    expected_size = raw[:, 2:4].float().exp().flatten() * 32
    assert (expected_size > torch.finfo(torch.float16).max).all()
    torch.testing.assert_close(decoded[0, 0, 2:4], expected_size)
    (decoded[..., 2:4] / 32).sum().backward()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("problem,exception,message", [
    ("class_id", ValueError, "class IDs must be integers"),
    ("logit", RuntimeError, "non-finite box predictions or class/objectness logits"),
])
def test_training_reports_invalid_inputs_before_label_assignment(problem, exception, message):
    exp = get_exp(exp_name="yolox-s")
    exp.num_classes = 3
    head = exp.get_model().head
    outputs = torch.tensor([[[4., 4., 8., 8., 0., 0., 0., 0.]]])
    labels = torch.tensor([[[1., 4., 4., 8., 8.]]])
    grid = torch.zeros(1, 1)
    stride = torch.full((1, 1), 8.)
    if problem == "class_id":
        labels[0, 0, 0] = exp.num_classes
    else:
        outputs[0, 0, 5] = float("nan")

    with pytest.raises(exception, match=message):
        head.get_losses(None, [grid], [grid], [stride], labels, outputs, [], torch.float32)
