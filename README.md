# Modular Infrared UAV Detector: SR-C2f + PG-P2F + SSA

This repository releases **one configuration only**: the final YOLOv8n-based
detector trained with SR-C2f (A), PG-P2F (B), and SSA (C).
It contains the trained weights, model definition, custom components, inference,
validation, and an optional single-device training entry. Baselines, ablations,
other detector families, datasets, and private training manifests are not included.

## Visual Results

<p align="center">
  <img src="assets/qualitative_comparison.jpg" width="92%" alt="Qualitative comparison of the proposed method with YOLOv8, YOLO11, DETR and D-FINE on MVMS.">
</p>
<p align="center"><em>Qualitative detection comparison on the MVMS dataset.</em></p>

<p align="center">
  <img src="assets/small_target_scale_detail.jpg" width="92%" alt="Magnified views of extremely small UAV targets and their scale variation.">
</p>
<p align="center"><em>Extremely small UAV targets in air-to-air infrared scenes and magnified close-up views.</em></p>

## Components

| Paper name | Code | Role |
|---|---|---|
| SR-C2f | `modules/scale_route.py` | Spatial routing of signed local differences and contextual features |
| PG-P2F | `modules/phase_p2_warm.py` | Phase-conditioned shallow-feature modulation and P2 fusion |
| SSA | `modules/ssa_assigner.py`, `ssa_callbacks.py` | Training-time task-aligned assignment adjustment |

The model has P2/P3/P4/P5 strides of 4/8/16/32. At a 640×640 input, the feature
maps have spatial sizes 160/80/40/20. SSA does not add an inference layer;
the checkpoint comes from training **with SSA**, although the inference graph
is the same as the A+B configuration.

## Installation

Use a dedicated environment with Python 3.11. Install matching PyTorch and
Torchvision builds for your CPU/CUDA platform, then install the requirements:

```bash
python -m pip install -r requirements.txt
```

The historical training environment was Python 3.11.14, PyTorch 2.5.1+cu124,
and a modified Ultralytics 8.3.9 project. This standalone package uses the
**unmodified pip release `ultralytics==8.3.9`**, with the two custom modules
registered in memory. It does not overwrite the installed package. A different
Ultralytics version is deliberately rejected rather than silently changing the
model parser. See `records/verification.json` for the actual local checks.

## Inference

Run commands from the repository root:

```bash
python predict.py --source /path/to/images --device 0
python predict.py --source /path/to/video.mp4 --device cpu
```

For Python use:

```python
from runtime import load_model
model = load_model()
results = model.predict(source="/path/to/image.png", imgsz=640, device="cpu")
```

`weights/best.pt` is a **state-dict checkpoint**, extracted from the historical
best model without changing any tensor values. Use `load_model()` rather than
`YOLO("weights/best.pt")`. This avoids publishing the original pickle object,
local data paths, and training metadata. The loader reconstructs the supplied
YAML and requires an exact state-dict match.

## Validation

Prepare the same images, labels, and split you want to evaluate, in Ultralytics
detection format. A dataset YAML minimally specifies `path`, `train`, `val`,
`test`, and `names: {0: aircraft}`. The paths refer to your local dataset.

```bash
python validate.py --data /path/to/dataset.yaml --split test --device 0
```

Historical **training-run validation** at the selected epoch recorded:

| Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) |
|---:|---:|---:|---:|
| 85.462 | 66.118 | 80.395 | 45.685 |

These are historical CSV values, not newly measured test-set results. Changing
the split, evaluator, preprocessing, or environment can change the results.
The full original dataset evaluation has not been rerun for this release.
The model has 2,753,364 parameters before fusion; this is not a fresh FPS or
GFLOPs measurement.

## Optional training of the complete configuration

```bash
python train.py --data /path/to/dataset.yaml --device 0
```

This starts a new randomly initialized A+B+C training run. It does not resume
the supplied checkpoint. SSA is disabled in epochs 1–5, ramps from epoch 6,
and reaches full strength at epoch 15 (`strength=0.5`). Use a single device.
The effective historical settings are recorded in
`records/training_settings.json`. This entry is a standalone integration of
the core components, not a byte-for-byte copy of the original training fork.
The local checks validate loss/backward execution, not full retraining
equivalence or guaranteed reproduction of historical metrics.

## Dataset

The MVMS infrared UAV dataset is **not** included in this repository. It is hosted on Baidu Netdisk:

- Link: https://pan.baidu.com/s/1jB1rbEyaLPAWPjA0uc-oxg?pwd=svxh
- Access code: `svxh`
- Download and extract it to `data/`, keeping the `images/` and `labels/` layout described in `data/dataset.yaml`.
- The dataset is also available from the corresponding author on reasonable request.

## Files

- `weights/best.pt`: final trained parameters and class names only.
- `models/yolov8n-abc.yaml`: full A+B inference architecture.
- `modules/`: the two feature modules and the SSA training logic.
- `runtime.py`: pinned-version registration and strict checkpoint loader.
- `predict.py`, `validate.py`, `train.py`: public entry points.
- `records/training_results.csv`: historical training curve values.
- `records/training_settings.json`: recorded settings without private paths.
- `records/verification.json`: measured packaging/inference/SSA checks.
- `SHA256SUMS.json`: release file integrity hashes.

## License and attribution

Released under AGPL-3.0; see `LICENSE`. C2f, TaskAlignedAssigner, the base
detector, and the training/validation framework are provided by
[Ultralytics](https://github.com/ultralytics/ultralytics). This repository retains
upstream notices and does not claim the base operators, P2 strategy, or framework
as new work. The paper-specific components are described above. Add the final
paper citation once publication details are available.

> （注：部分内容由豆包 AI 生成）