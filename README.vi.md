[English](README.md) · [Tiếng Việt](README.vi.md)

<hr>

# Phân vùng cảnh đường phố

[![Ghi nhận đóng góp](https://img.shields.io/badge/Contributor%20credits-3%20accounts-2563eb)](#đóng-góp)

Dự án phân vùng từng pixel trong ảnh hoặc video đường phố thành bốn lớp gồm đường, phương tiện, người đi bộ và nền. Nhóm so sánh U-Net, Fast-SCNN, ENet và SegFormer-B0 trên Cityscapes. Repository có script huấn luyện, đánh giá bằng PyTorch, demo Streamlit và một checkpoint U-Net để chạy inference (suy luận) trên ảnh và video.

| Ảnh thật | Mask dự đoán | Overlay |
| --- | --- | --- |
| ![Khung hình đường phố Việt Nam của dự án](docs/readme/street-input.png) | ![Mask bốn lớp do U-Net dự đoán](docs/readme/street-mask.png) | ![Mask U-Net phủ lên ảnh đường phố](docs/readme/street-overlay.png) |

Checkpoint U-Net ở epoch 55 chạy trên một khung hình thật của dự án. Màu tím là đường, xanh dương là phương tiện, đỏ là người đi bộ và người điều khiển xe, xanh lá là nền. Đây là ví dụ để quan sát kết quả dự đoán.

[Chạy ảnh mẫu trên CPU](#chạy-nhanh) · [Xem kết quả benchmark](#kết-quả)

## Mục lục

- [Chạy nhanh](#chạy-nhanh)
- [Kết quả](#kết-quả)
- [Huấn luyện và kiểm thử](#huấn-luyện-và-kiểm-thử)
- [Cấu trúc repository](#cấu-trúc-repository)
- [Đóng góp](#đóng-góp)
- [Điều kiện sử dụng](#điều-kiện-sử-dụng)

## Chạy nhanh

Dùng Python 3.12 và [uv](https://docs.astral.sh/uv/getting-started/installation/). Sau khi clone, chạy các lệnh từ thư mục gốc của repository.

```bash
git clone https://github.com/ti014/street-scene-segmentation.git
cd street-scene-segmentation
uv venv --python 3.12
uv pip install -r requirements.txt
```

Lệnh dưới đây chạy trên đúng ảnh minh họa ở đầu trang. Bạn có thể thay đường dẫn ảnh mẫu bằng ảnh của mình.

```bash
uv run python scripts/predict_image.py --device cpu --image docs/readme/street-input.png --output-dir outputs/quickstart-image
```

Lệnh kiểm tra checksum của checkpoint rồi lưu mask mã lớp (`mask.png`), mask tại độ phân giải của mô hình (`mask-model.png`), mask màu (`mask-color.png`), ảnh phủ mask (`overlay.png`) và metadata (`prediction.json`). Dùng thư mục đầu ra mới cho mỗi lần chạy.

Để tải ảnh hoặc video lên, chạy Streamlit rồi mở [localhost:8501](http://127.0.0.1:8501).

```bash
uv run python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

## Kết quả

Bảng ghi trung bình và độ lệch chuẩn mẫu qua seed 42, 43 và 44 ở kích thước 256 × 512. Cả năm cấu hình dùng batch size 4, Adam với learning rate `1e-4`, ImageNet normalization và cross-entropy kết hợp Dice. Tập Cityscapes validation gồm 500 ảnh được dùng để chọn checkpoint và tính các kết quả trong bảng.

| Mô hình | mIoU trên Cityscapes validation (%) |
| --- | ---: |
| U-Net, huấn luyện từ đầu | 79,70 ± 0,38 |
| Fast-SCNN, huấn luyện từ đầu | 71,85 ± 0,24 |
| ENet, huấn luyện từ đầu | 76,01 ± 0,44 |
| SegFormer-B0, huấn luyện từ đầu | 74,49 ± 0,37 |
| SegFormer-B0, encoder ImageNet-1K | 84,47 ± 0,07 |

mIoU là giá trị trung bình của tỷ lệ phần giao trên phần hợp qua bốn lớp.

![mIoU trên Cityscapes validation theo FPS xử lý ảnh đơn trên Jetson Orin Nano](docs/readme/jetson-quality-speed.png)

Trục ngang là tốc độ xử lý ảnh đơn bằng CUDA trên Jetson Orin Nano ở batch size 1 và kích thước đầu vào 256 × 512. Phép đo tính từ preprocessing, truyền dữ liệu, suy luận đến khôi phục kích thước mask.

## Huấn luyện và kiểm thử

Tải `leftImg8bit_trainvaltest.zip` và `gtFine_trainvaltest.zip` từ [Cityscapes](https://www.cityscapes-dataset.com/) rồi đặt vào `data/`. Ví dụ dưới đây huấn luyện một epoch trên CPU. Dùng `--device cuda` nếu máy có bản PyTorch tương thích với CUDA.

```bash
uv run python scripts/prepare_cityscapes.py
uv run python scripts/preprocess_cityscapes.py --workers 2
uv run python scripts/train_baseline.py --config configs/unet-ce-dice-early-stop.yaml --device cpu --epochs 1 --output-dir outputs/my-unet
uv run python scripts/evaluate_checkpoint.py --checkpoint checkpoints/my-unet/best.pt --device cpu --output-dir outputs/my-eval
```

Lệnh đánh giá lưu IoU theo lớp và mIoU vào thư mục đầu ra. Các cấu hình huấn luyện nằm trong [configs/](configs/). Kiểm thử SegFormer dùng Transformers 5.25.0 và PyTorch từ 2.8. Trình nạp cũng đọc được checkpoint từ phiên bản Transformers cũ của dự án để chạy suy luận.

```bash
uv pip install -r requirements.txt -r requirements-segformer.txt -r requirements-dev.txt
uv run python -m pytest -q
```

## Cấu trúc repository

```text
app/              Demo ảnh và video bằng Streamlit
checkpoints/      Trọng số suy luận U-Net
configs/          Cấu hình huấn luyện và manifest của demo
docs/readme/      Ảnh mẫu thật, kết quả dự đoán và biểu đồ benchmark
scripts/          Chuẩn bị dữ liệu, huấn luyện, đánh giá, suy luận và benchmark
src/
  data/           Đọc dữ liệu, ánh xạ nhãn và biến đổi đầu vào
  models/         Kiến trúc và hàm khởi tạo mô hình
  training/       Vòng lặp huấn luyện, cấu hình và hàm loss
  evaluation/     Metric phân vùng và visualization
  inference/      Suy luận trên ảnh và video
tests/            Kiểm thử đơn vị và tích hợp
```

## Đóng góp

Phần đóng góp trong dự án gốc được ghi nhận theo tài khoản GitHub.

- [@ti014](https://github.com/ti014) — triển khai mô hình, pipeline huấn luyện, inference và benchmark trên Jetson.
- [@nguyentrinhbt](https://github.com/nguyentrinhbt) — ánh xạ nhãn Cityscapes, dataset, augmentation, công cụ đánh giá và visualization kết quả phân vùng.
- [@nguyentinbt](https://github.com/nguyentinbt) — merge pull request ánh xạ nhãn Cityscapes.

Nếu thấy dự án hữu ích, bạn có thể bấm **Star** trên GitHub.

## Điều kiện sử dụng

Mã nguồn dự án chưa có giấy phép riêng. Trọng số U-Net đi kèm được lấy từ mô hình huấn luyện trên Cityscapes. Dùng trọng số theo điều khoản phi thương mại của Cityscapes. Tải dataset trực tiếp từ Cityscapes. Các encoder pretrained của bên thứ ba có điều khoản riêng. [Giấy phép Cityscapes](https://www.cityscapes-dataset.com/license/)
