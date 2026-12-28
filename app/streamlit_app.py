"""Streamlit demo for image and video segmentation."""

from pathlib import Path
import hashlib
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import av
import numpy as np
import torch
from PIL import Image

from src.data.inspection import CLASS_COLORS
from src.inference.pipeline import (
    CLASS_NAMES, decode_image, load_demo_segmenter, load_demo_spec, png_bytes,
)
from src.inference.video import predict_video


@st.cache_resource
def cached_model(checkpoint: str, digest: str, epoch: int, loss: str,
                 image_size: tuple[int, int], modified_ns: int, size: int, device: str):
    """Cache by selection, device and file version."""
    return load_demo_segmenter({"checkpoint": Path(checkpoint), "sha256": digest,
                               "epoch": epoch, "loss": loss, "image_size": list(image_size)},
                              device=device)


def choose_device() -> str:
    """Prefer Jetson CUDA when PyTorch exposes it, and let the user choose CPU."""
    options = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    selected = st.selectbox("Thiết bị suy luận", options, index=0,
                            format_func=lambda item: "GPU Jetson (CUDA)" if item == "cuda" else "CPU",
                            key="inference_device")
    st.caption("PyTorch dùng CUDA trên GPU Orin." if selected == "cuda" else
               "Đang chạy PyTorch trên CPU.")
    return selected


def video_demo(spec: dict, device: str) -> None:
    """Upload, preview frame-by-frame and download a complete silent overlay."""
    st.caption("Video được suy luận từng frame. Trong lúc chạy, khung xem trước sẽ "
               "được cập nhật trực tiếp kèm FPS tạm thời; MP4 cuối vẫn giữ đủ frame "
               "và không có âm thanh.")
    upload = st.file_uploader("Chọn video MP4, MOV, AVI hoặc MKV",
                              type=["mp4", "mov", "avi", "mkv"], key="video_upload")
    if upload is None:
        st.session_state.pop("video_prediction", None)
        st.info("Chọn một video cảnh đường phố để bắt đầu.")
        return
    payload = upload.getvalue()
    checkpoint = spec["checkpoint"]
    if not checkpoint.is_file():
        st.session_state.pop("video_prediction", None)
        st.error("Chưa có checkpoint CE + Dice trên máy. Xem README.vi.md.")
        return
    version = checkpoint.stat()
    alpha = st.slider("Độ đậm của mask trên video", 0.0, 1.0, 0.45, 0.05)
    identity = (hashlib.sha256(payload).hexdigest(), spec["sha256"], spec["epoch"],
                spec["loss"], tuple(spec["image_size"]), version.st_mtime_ns, version.st_size,
                alpha, device)
    saved = st.session_state.get("video_prediction")
    if saved is not None and saved[0] != identity:
        st.session_state.pop("video_prediction", None)
    if st.button("Phân vùng video", type="primary"):
        st.session_state.pop("video_prediction", None)
        bar = st.progress(0.0, text="Đang nạp mô hình…")
        preview_slot = st.empty()
        preview_meta = st.empty()
        started = perf_counter()
        last_preview_at = started - 1.0

        def update(count: int, total: int, fps: float) -> None:
            fraction = min(count / total, 1.0) if total > 0 else 0.0
            bar.progress(fraction, text=f"Đã xử lý {count} frame · FPS suy luận: {fps:.2f}")

        def render_preview(count: int, total: int, inference_fps: float,
                           frame: np.ndarray) -> None:
            nonlocal last_preview_at
            now = perf_counter()
            # Giới hạn số lần gửi ảnh qua websocket; không giới hạn số frame được
            # suy luận hoặc ghi vào MP4.
            if count != 1 and (total <= 0 or count != total) and now - last_preview_at < 0.12:
                return
            last_preview_at = now
            preview = Image.fromarray(frame)
            preview.thumbnail((960, 540), Image.Resampling.LANCZOS)
            total_label = str(total) if total > 0 else "?"
            preview_slot.image(preview, caption=f"Xem trước live · frame {count}/{total_label}",
                               width="stretch")
            elapsed = max(now - started, 1e-9)
            processing_fps = count / elapsed
            preview_meta.caption(f"FPS suy luận hiện tại: {inference_fps:.2f} · "
                                 f"FPS xử lý hiện tại: {processing_fps:.2f} · "
                                 "Preview có thể cập nhật thưa hơn để UI không bị nghẽn.")

        try:
            model = cached_model(str(checkpoint), spec["sha256"], spec["epoch"], spec["loss"],
                                 tuple(spec["image_size"]), version.st_mtime_ns, version.st_size, device)
            with st.spinner("Đang phân vùng và tạo video overlay…"):
                result = predict_video(payload, model, alpha, progress=update,
                                       preview=render_preview)
            st.session_state["video_prediction"] = (identity, result)
            bar.progress(1.0, text=f"Hoàn tất {result.frame_count} frame")
        except (av.FFmpegError, OSError, ValueError, RuntimeError, KeyError) as exc:
            bar.empty()
            preview_slot.empty()
            preview_meta.empty()
            st.error(f"Không thể xử lý video. Hãy chọn tệp video hợp lệ. Chi tiết: {exc}")
            return
    saved = st.session_state.get("video_prediction")
    if saved is None or saved[0] != identity:
        return
    result = saved[1]
    cols = st.columns(3)
    cols[0].metric("FPS suy luận", f"{result.inference_fps:.2f}")
    cols[1].metric("FPS xử lý video", f"{result.processing_fps:.2f}")
    cols[2].metric("FPS video gốc", f"{result.source_fps:.2f}")
    st.caption(f"Thiết bị: {result.device} · {result.frame_count} frame · "
               f"tổng thời gian {result.elapsed_seconds:.2f} giây. FPS suy luận tính từ "
               "preprocess, model và tạo mask. FPS xử lý video còn tính đọc, overlay, "
               "encode và cập nhật tiến độ; không tính upload, nạp model hay phát video.")
    st.video(result.mp4, format="video/mp4")
    st.download_button("Tải video overlay MP4", result.mp4, "overlay.mp4", "video/mp4")
    st.caption("Giữ mọi frame và timestamp; không bỏ frame để tăng FPS. "
               "Không có ground truth nên demo không tính accuracy hoặc IoU.")


def main() -> None:
    """Keep image selection, inference, and rendered results tied to one input."""
    st.set_page_config(page_title="Phân vùng cảnh đường phố", layout="wide")
    st.title("Phân vùng cảnh đường phố")
    manifest = load_demo_spec()
    model_specs = [model for model in manifest.get("models", [])
                   if model["checkpoint"].is_file()] or [manifest]
    if manifest.get("models"):
        spec = st.selectbox("Mô hình triển khai", model_specs,
                            format_func=lambda item: item["name"],
                            key="deployment_model")
        spec = {**manifest, **spec}
    else:
        spec = manifest
    st.write(f'{spec["name"]} · checkpoint epoch {spec["epoch"]}')
    st.caption("4 lớp: road, vehicle, pedestrian (gồm person/rider), background.")

    device = choose_device()
    source = st.radio("Nguồn dữ liệu", ["Tải ảnh lên", "Ảnh mẫu validation", "Tải video lên"], horizontal=True)
    if source == "Tải video lên":
        st.session_state.pop("prediction", None)
        video_demo(spec, device)
        return
    st.session_state.pop("video_prediction", None)
    payload = None
    if source == "Tải ảnh lên":
        upload = st.file_uploader("Chọn ảnh PNG hoặc JPEG", type=["png", "jpg", "jpeg"])
        if upload is not None:
            payload = upload.getvalue()
    else:
        available = [sample for sample in spec["samples"] if sample["path"].is_file()]
        if available:
            selected = st.selectbox("Ảnh mẫu", available, format_func=lambda sample: sample["name"])
            payload = selected["path"].read_bytes()
            st.caption("Ảnh thuộc validation, dùng để minh họa; không phải ảnh kiểm thử độc lập.")
        else:
            st.info("Chưa có dữ liệu ảnh mẫu trên máy. Bạn có thể chọn Tải ảnh lên.")
    if payload is None:
        st.session_state.pop("prediction", None)
        st.info("Chọn một ảnh cảnh đường phố để bắt đầu.")
        return
    try:
        image = decode_image(payload)
    except (OSError, ValueError) as exc:
        st.session_state.pop("prediction", None)
        st.error(f"Không đọc được ảnh. Hãy chọn một tệp PNG/JPEG hợp lệ. Chi tiết: {exc}")
        return

    checkpoint = spec["checkpoint"]
    if not checkpoint.is_file():
        st.session_state.pop("prediction", None)
        st.error("Chưa có checkpoint CE + Dice trên máy. Xem README.vi.md để đặt đúng checkpoint đã chọn.")
        return
    version = checkpoint.stat()
    identity = (hashlib.sha256(payload).hexdigest(), spec["sha256"], spec["epoch"],
                spec["loss"], tuple(spec["image_size"]), version.st_mtime_ns, version.st_size, device)
    saved = st.session_state.get("prediction")
    if saved is not None and saved[0] != identity:
        st.session_state.pop("prediction", None)
    if st.button("Phân vùng ảnh", type="primary"):
        try:
            with st.spinner(f"Đang phân vùng ảnh trên {device.upper()}…"):
                model = cached_model(str(checkpoint), spec["sha256"], spec["epoch"], spec["loss"],
                                     tuple(spec["image_size"]), version.st_mtime_ns, version.st_size, device)
                st.session_state["prediction"] = (identity, model.predict(image))
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.session_state.pop("prediction", None)
            st.error(f"Không thể chạy mô hình: {exc}")
            return

    saved = st.session_state.get("prediction")
    if saved is None or saved[0] != identity:
        st.image(image, caption="Ảnh đầu vào", width=640)
        return
    result = saved[1]
    cols = st.columns(2)
    cols[0].metric("FPS suy luận (1 ảnh)", f"{result.fps:.2f}")
    cols[1].metric("Thời gian suy luận", f"{result.elapsed_seconds * 1000:.1f} ms")
    st.caption(f"Thiết bị: {device.upper()}. Đo từ preprocessing đến mask ở kích thước "
               "ảnh gốc; không tính upload, nạp model, overlay hay hiển thị. FPS một ảnh "
               "là nghịch đảo thời gian suy luận, không phải tốc độ video liên tục.")
    alpha = st.slider("Độ đậm của mask trên overlay", 0.0, 1.0, 0.45, 0.05)
    overlay = result.overlay(alpha)
    for column, content, caption in zip(st.columns(3),
                                        [result.image, result.color_mask(), overlay],
                                        ["Ảnh đầu vào", "Mask dự đoán", "Overlay"]):
        column.image(content, caption=caption, width="stretch")
    for column, (class_id, name) in zip(st.columns(4), CLASS_NAMES.items()):
        color = "#" + "".join(f"{channel:02x}" for channel in CLASS_COLORS[class_id])
        column.markdown(f'<span style="color:{color};font-size:24px">■</span> {class_id}: {name}',
                        unsafe_allow_html=True)
    height, width = spec["image_size"]
    st.caption(f"Mô hình resize trực tiếp ảnh về {width}×{height}. Mask được phóng về kích thước "
               "ảnh bằng nearest-neighbor để tạo overlay; thao tác này không bổ sung chi tiết.")
    st.caption("Ảnh tải lên không có ground truth nên demo không tính IoU hoặc accuracy. "
               "Người nhỏ, người ở xa và ảnh tối vẫn có thể bị bỏ sót.")
    cols = st.columns(3)
    cols[0].download_button("Tải mask nhãn 0–3", png_bytes(result.mask), "mask.png", "image/png")
    cols[1].download_button("Tải mask màu", png_bytes(result.color_mask()), "mask-color.png", "image/png")
    cols[2].download_button("Tải overlay", png_bytes(overlay), "overlay.png", "image/png")


if __name__ == "__main__":
    main()
