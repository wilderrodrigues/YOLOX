# SineReLU with a WaLU surrogate gradient

`act sinerelu_walu` uses SineReLU in the forward pass and WaLU's derivative
in the backward pass. This is a separate training experiment alongside
ordinary SineReLU and ordinary WaLU.

The inspiration is surrogate-gradient learning in
[NeuroVLA, Section 4.4.4](https://arxiv.org/html/2601.14628v2#S4.SS4.SSS4),
which uses a fast-sigmoid surrogate for spike gradients. Here the surrogate
is the existing per-sample WaLU. This does not imply the speed or accuracy
results from the spiking model transfer to YOLOX.

## Forward and backward

For input `x`, forward is exactly the existing SineReLU formula:

```python
wave = epsilon * (torch.sin(x) - torch.cos(x))
y = torch.maximum(wave, x)
```

The default `epsilon=0.0025` is fixed and is not learned. Inputs must be batched
with shape `(N, ...)` and at least two dimensions, as required by WaLU.

Given an incoming loss gradient `g`, backward returns:

```text
grad_x = J_WaLU(x).T @ g
```

This is the vector-Jacobian product of WaLU evaluated at the original input,
including derivatives of its mean negative and mean positive bounds across
all non-batch dimensions. It does not evaluate `WaLU(g)` or evaluate WaLU
at the SineReLU output. For example, with
`x=[-6, -2, 1, 9]` and `g=[2, -3, 4, -5]`, backward returns
`[1, -2, 1.5, -2.5]`. Gradients from clipped outputs redistribute through
the corresponding sign's mean.

The implementation uses a custom `torch.autograd.Function` with vectorized
tensor operations, without constructing a nested autograd graph or a full
Jacobian. Only the input is saved in forward; WaLU statistics are computed in
backward. Clipping ties follow PyTorch's `minimum`/`maximum` half-gradient
convention, including coincident bounds at zero. Missing signs use zero bounds
and a denominator of at least one.

FP16/BF16 inputs use FP32 statistics and backward reductions. Bounds are rounded
to the input dtype before clipping comparisons, matching WaLU. FP32 backward
accumulation avoids native low-precision bound-gradient sum overflow; results
can therefore differ from native WaLU's low-precision rounding. FP64 inputs
retain FP64 calculations. Inputs and incoming gradients are never modified in
place. The surrogate supports first-order backward only.

The module has no learned parameters, buffers, or running statistics. Both
training and evaluation produce SineReLU outputs. With `torch.no_grad()` or
`torch.inference_mode()`, it executes ordinary SineReLU and never computes
WaLU statistics. If gradients are requested in evaluation mode, the same
WaLU surrogate rule applies.

## Train, resume, and evaluate

```bash
poetry run python tools/train.py -n yolox-s --device cuda -d 1 -b 8 --fp16 \
  -expn yolox_s_sinerelu_walu act sinerelu_walu
```

This selects the hybrid for the backbone, neck, and hidden detection-head
convolutions through the existing experiment override. The trainer, optimizer,
learning-rate schedule, and gradient scaler operate normally.

Keep the override at the end of the command. Use the same `act sinerelu_walu`
when resuming or evaluating the checkpoint:

```bash
poetry run python tools/train.py -n yolox-s --device cuda -d 1 -b 8 --fp16 \
  --resume -expn yolox_s_sinerelu_walu act sinerelu_walu

poetry run python tools/eval.py -n yolox-s --device cuda -d 1 -b 8 --fp16 \
  -c YOLOX_outputs/yolox_s_sinerelu_walu/best_ckpt.pth act sinerelu_walu
```

Activation selection is not stored in the parameter `state_dict`, so loading
weights does not select the activation automatically. A plain SineReLU model
with the same weights gives identical inference outputs; ordinary WaLU does not.

Replacing the derivative can change gradient magnitudes substantially. Tiny
synthetic YOLOX-S checks produced larger gradients with the hybrid than with
ordinary SineReLU; the integration test uses a small optimizer step. Run a short
COCO pilot to check losses, validation AP, and FP16 behavior before a long run.
Training speed and convergence improvements remain experimental.

## Benchmark before full training

```bash
poetry run python tools/benchmark_activations.py --device cuda -b 8 --fp16 \
  --sizes 640 800 --warmup 10 --iterations 50 --output activation-benchmark.json
```

The default comparison is ReLU, SineReLU, WaLU, and `sinerelu_walu`. Add
`--activations silu sinerelu walu sinerelu_walu` to compare against SiLU instead.
Adapt `--sizes` to the resolutions in your training experiment. Each fixed size
is measured separately with the same seed and batch size across activations.

Two scopes are measured (`--scope activation`, `--scope model`, or `--scope all`):

- **Activation:** forward and backward on a representative YOLOX-S stem feature
  tensor `(N, 32, size/2, size/2)`, with a fixed incoming random gradient and no
  optimizer. Inputs use FP16 when requested; this measurement uses unscaled
  gradients and disables in-place activation for a consistent leaf-input test.
- **Model:** a synthetic YOLOX-S training step with 80 classes, one ground-truth
  box per image, forward/loss calculation, backward, and SGD with YOLOX's normal
  parameter groups and steady-state learning rate. CUDA FP16 uses GradScaler.

CUDA is warmed up and synchronized around timing. The JSON report includes
mean step time, images per second, peak CUDA allocated/reserved memory in MiB,
and the PyTorch/device/seed settings. Memory numbers include the live model,
optimizer, and inputs; CPU memory fields are null. Model results include final
loss, gradient scale, and the number of optimizer updates during timed steps.
Use `--device mps` without `--fp16` for Apple GPU measurements. MPS timings
synchronize Metal; its current tensor/driver allocations are reported separately
from the CUDA peak fields, which remain null on MPS.
Out-of-memory cases are reported so the remaining cases can continue. Results
are also saved after each completed case when `--output` is supplied.

Non-finite parameters, gradients/losses, and skipped optimizer updates are marked in `status`;
timings from those cases are not evidence of usable training throughput. Repeat
measurements on the target GPU before drawing performance conclusions.

This synthetic benchmark excludes data loading, augmentation, EMA, evaluation,
and checkpoint I/O. It does not measure COCO AP or predict full-run wall time.
Follow it with a short real-data pilot. A small CPU smoke run is:

```bash
poetry run python tools/benchmark_activations.py --device cpu -b 2 \
  --sizes 64 --warmup 1 --iterations 2
```

## Verify

```bash
poetry run pytest -q tests/models/test_sinerelu_walu.py
```

Tests compare forward values with SineReLU and arbitrary backward products with
native WaLU autograd, including rounded bounds, ties, missing signs, empty and
non-contiguous inputs, and per-sample independence. They also cover large
low-precision reductions, an inference export roundtrip, a YOLOX-S optimizer
step, and loading weights into a SineReLU model for identical inference. The
CUDA mixed-precision optimizer test runs when CUDA is available.

Finite-difference `gradcheck` of the hybrid forward is inappropriate because
the chosen backward intentionally differs from the derivative of SineReLU.
The existing ordinary WaLU and SineReLU numerical gradient tests remain valid.
