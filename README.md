# FINN-YOLOv5: Hardware-Aware YOLO for FPGA Deployment

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)

This repository trains quantized YOLO models (YOLOv1-tiny, YOLOv3, YOLOv3-tiny and YOLOv5) with quantization-aware training (QAT) and exports them to QONNX for deployment on Xilinx FPGAs with [FINN+](https://github.com/surajkarki66/finn-plus). Quantization is implemented with [Brevitas](https://github.com/Xilinx/brevitas). The training code builds on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and [quantized-yolov5](https://github.com/sefaburakokcu/quantized-yolov5).

## Key Features

- **Quantization-aware training** with Brevitas at several bit widths (2–8 bit weights and activations)
- **Axis-aligned and oriented (OBB) detection** heads
- **Standard and depthwise-separable (DWS) convolution** variants
- **QONNX export** ready for the FINN+ compilation flow
- **FINN build, evaluation and on-board inference scripts** for Pynq-Z1, ZCU104 and Alveo U250

## Repository Layout

| Path | Contents |
| --- | --- |
| `train.py`, `val.py`, `detect.py`, `export.py` | Training, validation, inference and QONNX export |
| `models/` | Model definitions (`yolo.py`, `quant_common.py`) and configs in `models/hub/` |
| `data/` | Dataset configs and hyperparameters (`data/hyps/`) |
| `scripts/` | QONNX inference and evaluation for OBB models, plus notebooks |
| `finn_scripts/compilation/` | FINN / FINN+ build configs per model and board |
| `finn_scripts/evaluation/` | On-FPGA accuracy evaluation (PYNQ and PyXRT) |
| `finn_scripts/inference/` | On-FPGA inference drivers |
| `train.sh`, `test.sh`, `export.sh` | Example command collections |

## Installation

### Prerequisites

- Python 3.10
- PyTorch >= 1.7.0
- CUDA (optional, for GPU training)

### Setup

```bash
git clone https://github.com/surajkarki66/finn_yolov5.git
cd finn_yolov5
```

Install the dependencies with pip:

```bash
pip install -r requirements.txt
```

Or with [uv](https://github.com/astral-sh/uv), which uses `pyproject.toml` and `uv.lock`:

```bash
uv sync
```

The QONNX scripts in `scripts/` also need the [`qonnx`](https://github.com/fastmachinelearning/qonnx) package.

## Quick Start

All commands run from the repository root.

### 1. Training

Pick a config from `models/hub/` (see [Model Configs](#model-configs)). Example on [WIDER FACE](http://shuoyang1213.me/WIDERFACE/):

```bash
python train.py --data data/widerface.yaml \
                --cfg models/hub/v1/conv/4w4a/yolov1-tiny-quant.yaml \
                --weights '' \
                --batch-size 128 \
                --hyp data/hyps/hyp.scratch-low.yaml
```

Results are saved to `runs/train/exp*/`. More examples are in `train.sh`.

### 2. Validation

```bash
python val.py --data data/widerface.yaml \
              --weights runs/train/exp/weights/best.pt \
              --imgsz 416 \
              --task test
```

More examples are in `test.sh`.

### 3. Inference

`detect.py` runs inference on a variety of sources and saves results to `runs/detect/`.

```bash
python detect.py --weights runs/train/exp/weights/best.pt --source 0                # webcam
python detect.py --weights runs/train/exp/weights/best.pt --source file.jpg         # image
python detect.py --weights runs/train/exp/weights/best.pt --source file.mp4         # video
python detect.py --weights runs/train/exp/weights/best.pt --source path/            # directory
python detect.py --weights runs/train/exp/weights/best.pt --source 'path/*.jpg'     # glob
python detect.py --weights runs/train/exp/weights/best.pt --source 'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream
```

### 4. Export to QONNX

`export.py` writes `<weights>.qonnx.onnx` next to the weights file. Use `--nodetect` to remove the Detect layer, which FINN does not map to hardware, and set `--model-type` to match the trained architecture:

```bash
python export.py --weights runs/train/exp/weights/best.pt \
                 --nodetect \
                 --model-type yolov5n \
                 --imgsz 416
```

`--model-type` choices: `yolov1-tiny`, `yolov3`, `yolov3n`, `yolov3n-single-scale`, `yolov3-tiny`, `yolov5s`, `yolov5m`, `yolov5n`, `yolov5n-single-scale`.

Sigmoid is used in the detection output during training. For the single-output models (`yolov1-tiny`, `yolov3n-single-scale`, `yolov5n-single-scale`), add `--use-hardtanh` to replace it with HardTanh at export time. More examples are in `export.sh`.

### 5. QONNX OBB Inference and Evaluation

The scripts in `scripts/` run the exported OBB models with FINN-style execution. Use the script that matches the architecture: `*_v3tiny.py`, `*_v3.py` or `*_v5.py`.

Predict and save annotated images:

```bash
python scripts/predict_qonnx_obb_v3tiny.py \
       --model runs/train/exp/weights/best.qonnx.onnx \
       --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml \
       --data path/to/data.yaml \
       --source path/to/images \
       --imgsz 416 \
       --save
```

Evaluate mAP:

```bash
python scripts/eval_qonnx_obb_v3tiny.py \
       --model runs/train/exp/weights/best.qonnx.onnx \
       --cfg models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml \
       --data path/to/data.yaml \
       --imgsz 416 \
       --task test
```

## Model Configs

Configs live in `models/hub/` and follow one layout:

```
models/hub/<family>/<conv type>/<precision>/[variant/]<model>.yaml
```

| Level | Values |
| --- | --- |
| `<family>` | `v1` (YOLOv1-tiny), `v3` (YOLOv3), `v3tiny` (YOLOv3-tiny), `v5` (YOLOv5) |
| `<conv type>` | `conv` (standard), `dws` (depthwise-separable) |
| `<precision>` | `4w4a`, `6w6a`, `8w8a` (weight/activation bits), `fp_model` (float baseline), `exp` (other bit-width experiments: 2w4a, 3w5a, 4w2a, 6w4a, 8w3a, …) |
| `[variant]` | `original` (with residual connections), `no-skip` (residuals removed for FINN); `normal` for YOLOv5 DWS |

Model sizes follow the YOLOv5 naming (`n`, `s`, `m`, `l`, `xl`/`x`). `-obb` marks oriented-bounding-box heads, `-single-scale` marks single-output heads, and `-dw` marks depthwise-separable models.

Examples:

- `models/hub/v1/conv/4w4a/yolov1-tiny-quant.yaml`: 4-bit YOLOv1-tiny
- `models/hub/v3tiny/conv/exp/yolov3n-tiny-obb-quant-4w4a.yaml`: 4-bit YOLOv3-tiny nano, OBB head
- `models/hub/v5/conv/4w4a/no-skip/yolov5n-quant-no-skip-single-scale.yaml`: 4-bit YOLOv5n, no residuals, single output
- `models/hub/v5/dws/8w8a/normal/yolov5s-quant-dw.yaml`: 8-bit depthwise-separable YOLOv5s

## FINN Integration

Exported QONNX models are compiled to FPGA bitstreams with [FINN+](https://github.com/surajkarki66/finn-plus), a fork of Xilinx [FINN](https://github.com/Xilinx/finn).

### Compilation

Build configs are organized as:

```
finn_scripts/compilation/<model>/[<output type>]/<FINN version>/<conv type>/<board>/
```

- `<model>`: `Tiny_YOLOv3`, `YOLOv3`, `YOLOv5`
- `<output type>` (Tiny-YOLOv3 only): `Single_Scale_Output`, `Multiple_Output`
- `<FINN version>`: `FINN+` (current flow), `FINN_DEV` / `FINN_Dev` and `FINN` (older Xilinx FINN flows)
- `<conv type>`: `Normal_Conv`, `DWS_Conv`
- `<board>`: `Pynq-Z1`, `ZCU104`, `U250`

Each FINN+ folder contains `build.yaml`, `model_cleanup.py`, `custom_steps.py` and `build_finn.sh`. To build, copy the exported model into the folder as `best.qonnx.onnx` and run:

```bash
cd finn_scripts/compilation/Tiny_YOLOv3/Single_Scale_Output/FINN+/Normal_Conv/ZCU104
bash build_finn.sh
```

The script cleans up the model with `model_cleanup.py` and then runs `finn build` with `build.yaml`.

### On-FPGA Evaluation and Inference

- `finn_scripts/evaluation/`: accuracy evaluation on the board for YOLOv3-tiny (single and two scale, detection and OBB) and YOLOv5n-OBB, using PYNQ or PyXRT drivers
- `finn_scripts/inference/`: inference drivers and notebooks for running YOLOv3-tiny on the board

## Acknowledgments

This project builds on [quantized-yolov5](https://github.com/sefaburakokcu/quantized-yolov5), the code for the paper "LPYOLO: Low Precision YOLO for Face Detection on FPGA" (EECSS 2022).

## References

- [quantized-yolov5](https://github.com/sefaburakokcu/quantized-yolov5)
- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
- [Brevitas](https://github.com/Xilinx/brevitas)
- [FINN](https://github.com/Xilinx/finn)
- [FINN+](https://github.com/surajkarki66/finn-plus)
- [QONNX](https://github.com/fastmachinelearning/qonnx)

## Author

- **Suraj Karki**: maintainer and developer

## License

This project is licensed under the GPL-3.0 License. See the [LICENSE](LICENSE) file for details.
