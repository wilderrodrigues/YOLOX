# Poetry environment

Use Python 3.13.7 or a newer 3.13/3.14 release, and Poetry 2.3 or newer.
The supported Python range is `>=3.13.7,<3.15`; later minors need a new wheel
compatibility check. PyTorch and torchvision are pinned to the compatible pair
`2.10.0` / `0.25.0`, with one committed lock for macOS CPU/MPS, Linux CPU, and Linux CUDA.
The wheel combinations follow the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/).

## Install

```bash
poetry env use 3.13.7
poetry sync
```

This creates an editable project environment. It does not replace an existing
`venv` directory; configure your IDE to use the path from `poetry env info --path`.
If using pyenv, install Python 3.13.7 first; `.python-version` selects that version.
Use `poetry run` before Python commands to select the project environment.

| Machine | Install | Default execution |
| --- | --- | --- |
| MacBook with Apple silicon | `poetry sync` | MPS when available, otherwise CPU |
| Linux without NVIDIA CUDA | `poetry sync` | CPU |
| Linux with an NVIDIA GPU | `poetry sync --extras cuda` | CUDA when available |

The default Linux install uses the official CPU wheels. The CUDA extra uses the
official CUDA 12.6 wheels, including the runtime libraries; an NVIDIA driver
compatible with CUDA 12.6 is required. Installing a system CUDA toolkit or NVCC
is unnecessary for normal training. This CUDA build is chosen for the RTX 2080
rather than a CUDA 13 build. CUDA wheels here target Linux x86-64.

The macOS wheels target Apple silicon and include the MPS backend for Apple GPU
acceleration. Intel Macs are not supported by this Python/PyTorch combination.
Linux uses headless OpenCV for server installs; use `--save_result` for demos.

Switch between CPU and CUDA installs with `poetry sync` and
`poetry sync --extras cuda`. Poetry cannot detect GPU hardware while resolving
dependencies; the extra chooses the wheels, and runtime detection chooses the
execution device. `poetry.toml` keeps installation from re-resolving these
mutually exclusive dependencies.

## Run and verify

```bash
poetry run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
poetry run pytest -q
poetry run python -m yolox.tools.train --help
poetry run python -m yolox.tools.eval --help
```

With your dataset configured, examples are:

```bash
poetry run python tools/train.py -n yolox-s --device cpu -b 2 act walu
poetry run python tools/train.py -n yolox-s --device cuda -d 1 -b 4 --fp16 act walu
poetry run python tools/train.py -n yolox-s --device mps -b 2 act walu
```

Training, evaluation, and demos default to `--device auto`, selecting CUDA first,
then MPS, then CPU. You can explicitly choose `cpu`, `cuda`, or `mps`.
CPU and MPS runs use one process and FP32, even if `--fp16` was supplied.
CUDA runs retain multi-GPU training, asynchronous prefetching, and mixed precision.
Batch size still needs to be measured on the training machine.

## Small MacBook training runs

No additional Poetry extra or CUDA installation is needed for MPS. Check
availability with:

```bash
poetry run python -c "import torch; print(torch.backends.mps.is_available())"
```

Use a supported Mac and an MPS-enabled PyTorch build. An explicitly requested
`--device mps` reports an error if it is unavailable; `--device auto` falls back
to CPU. See the [PyTorch MPS documentation](https://docs.pytorch.org/docs/2.10/notes/mps.html).

With your dataset configured, a small-resolution smoke run is:

```bash
poetry run python tools/train.py -n yolox-s --device mps -b 2 \
  -expn yolox_s_mps_smoke act walu max_epoch 1 data_num_workers 0 \
  input_size 320,320 test_size 320,320 multiscale_range 0
```

For converted VisDrone data, also append `data_dir /path/to/VisDrone-COCO
num_classes 10` to the overrides. An epoch still covers the full selected training
split; use a small dataset subset for short smoke sessions. Start with batch size
1 or 2 and measure memory on your Mac.

This implementation uses FP32 for MPS. `--fp16` and CUDA memory preallocation
(`--occupy`) are disabled with a message. MPS supports one training process:
omit `--devices` or use `-d 1`, with `--num_machines 1`. Data transfers use the
MPS device without CUDA streams or pinned CUDA memory. Grid decoding, IoU loss,
and native torchvision NMS execute on MPS; COCO metrics run on CPU through
pycocotools. SiLU, ReLU, SineReLU, WaLU, and `sinerelu_walu` are covered by
MPS optimizer-step tests.

Training reports current MPS tensor allocation in the GPU memory field; CUDA
continues reporting peak allocation. MPS benchmark timings synchronize Metal
before and after measurement:

```bash
poetry run python tools/benchmark_activations.py --device mps -b 2 \
  --sizes 320 --warmup 5 --iterations 20 --output mps-benchmark.json
```

MPS reports `current_allocated_mib` and `driver_allocated_mib`. The CUDA-style
peak memory fields remain null because PyTorch's MPS API does not expose those
peak statistics. Checkpoints can be loaded on CPU or MPS using `map_location`;
training and evaluation select it from the requested device.

Hardware-dependent tests skip when MPS is unavailable:

```bash
poetry run pytest -q tests/test_mps.py tests/test_portability.py
```

Standard COCO evaluation uses pycocotools on every platform. The optional C++
evaluation code remains in the package, but normal installation and evaluation
do not compile or require it.
Model summaries use PyTorch's built-in FLOP counter, so no legacy profiler
dependency is needed.

## Optional tools

```bash
poetry sync --with export
poetry sync --with docs
poetry run sphinx-build -b html docs /tmp/yolox-docs
poetry build
```

Include `--extras cuda` with these commands on your CUDA training machine.
ONNX tools and Sphinx are optional dependency groups. TensorRT/torch2trt and
MegEngine deployment integrations require their own vendor-specific environments.
W&B and MLflow remain optional integrations (`poetry add wandb` / `poetry add mlflow`).

Update dependencies with `poetry update`, and commit `pyproject.toml` and
`poetry.lock` together. CI installs the lock and runs tests/builds on Linux and
Apple-silicon macOS with Python 3.13.7 and 3.14.
