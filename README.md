[English](README.md) · [Tiếng Việt](README.vi.md)

<hr>

# Street Scene Segmentation

[![Contributor credits](https://img.shields.io/badge/Contributor%20credits-3%20accounts-2563eb)](#contributors)

Segment street images and videos into four classes covering road, vehicle, pedestrian, and background. The project compares U-Net, Fast-SCNN, ENet, and SegFormer-B0 on Cityscapes. It provides PyTorch training and evaluation scripts, a Streamlit demo, and a U-Net checkpoint for image and video inference.

| Real input | Predicted mask | Overlay |
| --- | --- | --- |
| ![Street frame from the project's Vietnam footage](docs/readme/street-input.png) | ![Four-class U-Net mask](docs/readme/street-mask.png) | ![U-Net prediction overlaid on the street frame](docs/readme/street-overlay.png) |

The included epoch-55 U-Net checkpoint produced this prediction on a real street frame from the project. Purple marks road, blue marks vehicles, red marks pedestrians and riders, and green marks background. The frame is a qualitative example.

[Run this sample on CPU](#quick-start) · [See the benchmarks](#results)

## Contents

- [Quick start](#quick-start)
- [Results](#results)
- [Training and tests](#training-and-tests)
- [Repository layout](#repository-layout)
- [Contributors](#contributors)
- [Usage terms](#usage-terms)

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). These commands run from the repository root after cloning.

```bash
git clone https://github.com/ti014/street-scene-segmentation.git
cd street-scene-segmentation
uv venv --python 3.12
uv pip install -r requirements.txt
```

Run inference on the same image shown above. You can replace the sample path with your own image.

```bash
uv run python scripts/predict_image.py --device cpu --image docs/readme/street-input.png --output-dir outputs/quickstart-image
```

The command checks the checkpoint checksum and saves a class-ID mask (`mask.png`), a mask at model resolution (`mask-model.png`), a color mask (`mask-color.png`), an overlay (`overlay.png`), and metadata (`prediction.json`). Each run needs a new output directory.

For image or video uploads, start Streamlit and open [localhost:8501](http://127.0.0.1:8501).

```bash
uv run python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

## Results

The table reports mean and sample standard deviation across seeds 42, 43, and 44 at 256 × 512. The five configurations used batch size 4, Adam at `1e-4`, ImageNet normalization, and cross-entropy plus Dice. The 500-image Cityscapes validation split was used for checkpoint selection and for these measurements.

| Model | Cityscapes validation mIoU (%) |
| --- | ---: |
| U-Net, trained from scratch | 79.70 ± 0.38 |
| Fast-SCNN, trained from scratch | 71.85 ± 0.24 |
| ENet, trained from scratch | 76.01 ± 0.44 |
| SegFormer-B0, trained from scratch | 74.49 ± 0.37 |
| SegFormer-B0, ImageNet-1K encoder | 84.47 ± 0.07 |

mIoU is the mean intersection over union across the four classes.

![Cityscapes validation mIoU versus single-image FPS on Jetson Orin Nano](docs/readme/jetson-quality-speed.png)

The horizontal axis shows single-image CUDA throughput on Jetson Orin Nano with batch size 1 and 256 × 512 inputs. The measurement covers preprocessing, device transfers, inference, and mask restoration.

## Training and tests

Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip` from [Cityscapes](https://www.cityscapes-dataset.com/) and place them in `data/`. The example runs one training epoch on CPU. Use `--device cuda` with a compatible CUDA-enabled PyTorch installation.

```bash
uv run python scripts/prepare_cityscapes.py
uv run python scripts/preprocess_cityscapes.py --workers 2
uv run python scripts/train_baseline.py --config configs/unet-ce-dice-early-stop.yaml --device cpu --epochs 1 --output-dir outputs/my-unet
uv run python scripts/evaluate_checkpoint.py --checkpoint checkpoints/my-unet/best.pt --device cpu --output-dir outputs/my-eval
```

The evaluation writes per-class IoU and mIoU to the output directory. Training recipes live in [configs/](configs/). SegFormer tests use the optional Transformers 5.25.0 runtime with PyTorch 2.8 or later. The loader accepts checkpoints from the project's older Transformers runtime for inference.

```bash
uv pip install -r requirements.txt -r requirements-segformer.txt -r requirements-dev.txt
uv run python -m pytest -q
```

## Repository layout

```text
app/              Streamlit image and video demo
checkpoints/      U-Net inference weights
configs/          Training recipes and demo manifest
docs/readme/      Real sample frame, predictions, and benchmark figure
scripts/          Data preparation, training, evaluation, inference, and benchmarking
src/
  data/           Dataset loaders, label mapping, and transforms
  models/         Model implementations and model factory
  training/       Training loop, configuration, and losses
  evaluation/     Segmentation metrics and visualization
  inference/      Image and video inference
tests/            Unit and integration tests
```

## Contributors

The original project contributions are credited by GitHub account.

- [@ti014](https://github.com/ti014) — model implementations, training pipeline, and Jetson inference and benchmarks.
- [@nguyentrinhbt](https://github.com/nguyentrinhbt) — Cityscapes label mapping, dataset and augmentation, evaluation tooling, and segmentation visualizations.
- [@nguyentinbt](https://github.com/nguyentinbt) — merged the Cityscapes label-mapping pull request.

If you find the project useful, you can star it on GitHub.

## Usage terms

The project source has no separate license grant. The included U-Net weights contain the inference parameters from training on Cityscapes. Use the weights under the Cityscapes non-commercial terms. Obtain the dataset directly from Cityscapes. Third-party pretrained encoders have their own terms. [Cityscapes license](https://www.cityscapes-dataset.com/license/)
