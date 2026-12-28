"""Codec, frame/timestamp preservation and failed-job cleanup proof."""

from fractions import Fraction
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import av
import numpy as np

from src.inference.pipeline import Prediction
from src.inference.video import predict_video


def encoded_video(width=32, height=16, timestamps=(0, 100, 350)) -> bytes:
    """Lossless variable-timestamp input, including support for odd dimensions."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=10)
        stream.width, stream.height = width, height
        stream.pix_fmt = "bgr0"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(timestamps):
            rgb = np.full((height, width, 3), 40 + i * 50, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return buffer.getvalue()


def display_video(rotation=0, aspect=Fraction(1, 1)) -> bytes:
    """MP4 with asymmetric pixels and the display metadata used by phone videos."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
        stream.sample_aspect_ratio = aspect
        stream.set_display_rotation(rotation)
        rgb = np.zeros((16, 32, 3), dtype=np.uint8)
        rgb[:8, :16], rgb[:8, 16:] = 40, 90
        rgb[8:, :16], rgb[8:, 16:] = 140, 190
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return buffer.getvalue()


class KnownSegmenter:
    device = "cpu"

    def __init__(self):
        self.seen = []

    def predict(self, image):
        rgb = np.array(image)
        self.seen.append(int(rgb[0, 0, 0]))
        mask = np.full(rgb.shape[:2], 2, dtype=np.uint8)
        return Prediction(rgb, mask, mask, elapsed_seconds=0.02)


class VideoTest(unittest.TestCase):
    def test_all_frames_timestamps_overlay_and_throughput(self):
        model = KnownSegmenter()
        progress = []
        previews = []
        result = predict_video(encoded_video(), model, alpha=0,
                               progress=lambda *args: progress.append(args),
                               preview=lambda *args: previews.append(args))
        self.assertEqual(model.seen, [40, 90, 140])
        self.assertEqual(result.frame_count, 3)
        self.assertAlmostEqual(result.inference_fps, 50)
        self.assertGreater(result.processing_fps, 0)
        self.assertEqual([item[0] for item in progress], [1, 2, 3])
        self.assertEqual([item[0] for item in previews], [1, 2, 3])
        # Some containers (including this VFR fixture) do not expose a frame
        # count before decoding, so zero means unknown rather than empty input.
        self.assertEqual([item[1] for item in previews], [0, 0, 0])
        self.assertEqual([item[2] for item in previews], [50, 50, 50])
        self.assertEqual([item[3].shape for item in previews], [(16, 32, 3)] * 3)
        self.assertTrue(all(item[3].dtype == np.uint8 for item in previews))
        with av.open(io.BytesIO(result.mp4)) as output:
            self.assertEqual(len(output.streams.audio), 0)
            self.assertEqual(output.streams.video[0].codec_context.name, "h264")
            frames = list(output.decode(video=0))
            self.assertEqual(len(frames), 3)
            for frame, pts, intensity in zip(frames, [0, 0.1, 0.35], model.seen):
                self.assertAlmostEqual(float(frame.pts * frame.time_base), pts, places=3)
                self.assertEqual(frame.to_ndarray(format="rgb24").shape, (16, 32, 3))
                self.assertLess(abs(float(frame.to_ndarray(format="rgb24").mean()) - intensity), 4)

    def test_odd_dimensions_are_padded_without_cropping(self):
        result = predict_video(encoded_video(33, 17), KnownSegmenter(), alpha=1)
        with av.open(io.BytesIO(result.mp4)) as output:
            frames = list(output.decode(video=0))
            self.assertEqual(frames[0].to_ndarray(format="rgb24").shape, (18, 34, 3))
            rgb = frames[0].to_ndarray(format="rgb24")
            self.assertLess(np.abs(rgb.astype(float) - np.array([220, 20, 60])).max(), 6)

    def test_rotation_applied_before_inference_and_not_repeated_on_playback(self):
        for rotation in (90, -90, 180):
            with self.subTest(rotation=rotation):
                payload = display_video(rotation=rotation)
                with av.open(io.BytesIO(payload)) as source:
                    frames = list(source.decode(video=0))
                    self.assertEqual(frames[0].rotation % 360, rotation % 360)
                    expected = np.rot90(frames[0].to_ndarray(format="rgb24"), rotation // 90)
                model = KnownSegmenter()
                with patch.object(model, "predict", wraps=model.predict) as predict:
                    result = predict_video(payload, model, alpha=0)
                np.testing.assert_array_equal(np.array(predict.call_args_list[0].args[0]), expected)
                with av.open(io.BytesIO(result.mp4)) as output:
                    frames = list(output.decode(video=0))
                    self.assertEqual(len(frames), 3)
                    self.assertEqual(frames[0].rotation, 0)
                    actual = frames[0].to_ndarray(format="rgb24")
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertLess(np.abs(actual.astype(float) - expected).max(), 8)
                    self.assertEqual([float(f.pts * f.time_base) for f in frames], [0, 0.1, 0.2])

    def test_non_square_pixels_normalized_before_inference_and_encoding(self):
        for aspect, width in ((Fraction(2, 1), 64), (Fraction(1, 2), 16)):
            with self.subTest(aspect=aspect):
                payload = display_video(aspect=aspect)
                with av.open(io.BytesIO(payload)) as source:
                    self.assertEqual(source.streams.video[0].sample_aspect_ratio, aspect)
                model = KnownSegmenter()
                with patch.object(model, "predict", wraps=model.predict) as predict:
                    result = predict_video(payload, model, alpha=0)
                self.assertEqual(predict.call_args_list[0].args[0].size, (width, 16))
                with av.open(io.BytesIO(result.mp4)) as output:
                    stream = output.streams.video[0]
                    self.assertEqual(stream.sample_aspect_ratio, Fraction(1, 1))
                    self.assertEqual(stream.display_aspect_ratio, Fraction(width, 16))
                    frame = next(output.decode(video=0))
                    self.assertEqual((frame.width, frame.height), (width, 16))

    def test_aspect_correction_precedes_rotation(self):
        model = KnownSegmenter()
        with patch.object(model, "predict", wraps=model.predict) as predict:
            result = predict_video(display_video(rotation=90, aspect=Fraction(2, 1)), model, alpha=0)
        image = np.array(predict.call_args_list[0].args[0])
        self.assertEqual(image.shape, (64, 16, 3))
        self.assertLess(abs(float(image[4, 4].mean()) - 90), 8)
        self.assertLess(abs(float(image[-5, -5].mean()) - 140), 8)
        with av.open(io.BytesIO(result.mp4)) as output:
            self.assertEqual(output.streams.video[0].display_aspect_ratio, Fraction(1, 4))
            frame = next(output.decode(video=0))
            self.assertEqual(frame.rotation, 0)
            self.assertEqual((frame.width, frame.height), (16, 64))

    def test_corrupt_or_audio_only_input_fails(self):
        with self.assertRaises(av.FFmpegError):
            predict_video(b"broken video", KnownSegmenter())
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b"\0\0" * 800)
        with self.assertRaisesRegex(ValueError, "không có luồng video"):
            predict_video(buffer.getvalue(), KnownSegmenter())

    def test_temporary_files_removed_after_success_and_failure(self):
        payload = encoded_video()
        with tempfile.TemporaryDirectory() as root:
            with patch("tempfile.tempdir", root):
                predict_video(payload, KnownSegmenter())
                self.assertEqual(list(Path(root).iterdir()), [])
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    with patch.object(KnownSegmenter, "predict", side_effect=RuntimeError("inference failed")):
                        predict_video(payload, KnownSegmenter())
                self.assertEqual(list(Path(root).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
