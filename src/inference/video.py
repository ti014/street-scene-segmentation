"""Sequential video segmentation with silent, browser-playable MP4 output."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Callable

import av
import numpy as np
from PIL import Image

from .pipeline import Segmenter


@dataclass
class VideoPrediction:
    """Finished overlay and measured throughput, distinct from playback rate."""

    mp4: bytes
    frame_count: int
    source_fps: float
    inference_seconds: float
    elapsed_seconds: float
    device: str

    @property
    def inference_fps(self) -> float:
        return self.frame_count / self.inference_seconds

    @property
    def processing_fps(self) -> float:
        return self.frame_count / self.elapsed_seconds


def predict_video(payload: bytes, segmenter: Segmenter, alpha: float = 0.45,
                  progress: Callable[[int, int, float], None] | None = None,
                  preview: Callable[[int, int, float, np.ndarray], None] | None = None
                  ) -> VideoPrediction:
    """Predict frames in display orientation; preserve timestamps and drop audio.

    Only one frame is held at a time. Temporary files/containers close even if
    decoding, inference, encoding or either callback fails. Output is published
    only after successful encoding. ``progress`` receives the completed frame
    count, total frame count and cumulative inference FPS. ``preview`` receives
    the same counters plus the current RGB overlay, allowing a caller such as
    Streamlit to render a live preview without coupling this module to a UI.
    Odd dimensions are padded by one edge pixel to support H.264 yuv420p without
    cropping the original frame. Normalize non-square pixels before applying
    display rotation, so inference and the square-pixel output both use the
    intended display geometry.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    started = perf_counter()
    count = 0
    inference_seconds = 0.0
    with tempfile.TemporaryDirectory(prefix="street-seg-video-") as folder:
        source_path = Path(folder) / "input-video"
        output_path = Path(folder) / "overlay.mp4"
        source_path.write_bytes(payload)
        with av.open(str(source_path)) as source:
            if not source.streams.video:
                raise ValueError("Tệp không có luồng video.")
            stream = source.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            if rate is None or rate <= 0:
                raise ValueError("Không đọc được FPS của video. Hãy chọn video có tốc độ khung hình hợp lệ.")
            time_base = stream.time_base or Fraction(1, 1) / rate
            aspect = stream.sample_aspect_ratio
            origin = None
            display_size = None
            with av.open(str(output_path), "w", format="mp4",
                         options={"movflags": "+faststart"}) as output:
                encoder = output.add_stream("libx264", rate=rate)
                encoder.pix_fmt = "yuv420p"
                encoder.sample_aspect_ratio = Fraction(1, 1)
                encoder.time_base = time_base
                encoder.codec_context.time_base = time_base
                encoder.options = {"preset": "ultrafast", "crf": "23"}
                for frame in source.decode(stream):
                    image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                    if aspect and aspect > 0 and aspect != 1:
                        image = image.resize((max(1, round(image.width * aspect)), image.height),
                                             Image.Resampling.BILINEAR)
                    if frame.rotation:
                        image = image.rotate(frame.rotation, resample=Image.Resampling.BILINEAR,
                                             expand=True)
                    if display_size is None:
                        display_size = image.size
                        encoder.width = image.width + image.width % 2
                        encoder.height = image.height + image.height % 2
                    elif image.size != display_size:
                        raise ValueError("Kích thước frame video thay đổi giữa chừng.")
                    prediction = segmenter.predict(image)
                    inference_seconds += prediction.elapsed_seconds
                    overlay = prediction.overlay(alpha)
                    preview_frame = overlay.copy() if preview is not None else None
                    if overlay.shape[:2] != (encoder.height, encoder.width):
                        overlay = np.pad(overlay, ((0, encoder.height - overlay.shape[0]),
                                                  (0, encoder.width - overlay.shape[1]), (0, 0)), mode="edge")
                    encoded_frame = av.VideoFrame.from_ndarray(overlay, format="rgb24")
                    if frame.pts is not None:
                        if origin is None:
                            origin = frame.pts
                        encoded_frame.pts = frame.pts - origin
                    else:
                        encoded_frame.pts = round(Fraction(count, 1) / rate / time_base)
                    encoded_frame.time_base = time_base
                    for packet in encoder.encode(encoded_frame):
                        output.mux(packet)
                    count += 1
                    if progress is not None:
                        progress(count, stream.frames, count / inference_seconds)
                    if preview is not None:
                        preview(count, stream.frames, count / inference_seconds, preview_frame)
                if count == 0:
                    raise ValueError("Video không có frame đọc được.")
                for packet in encoder.encode():
                    output.mux(packet)
            video_bytes = output_path.read_bytes()
    return VideoPrediction(video_bytes, count, float(rate), inference_seconds,
                           perf_counter() - started, str(segmenter.device))
