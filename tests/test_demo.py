"""Streamlit interaction proof with a temporary CPU checkpoint and image."""

import copy
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

from src.inference.pipeline import CLASS_NAMES, PROJECT_ROOT
from src.models import UNet


class DemoTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name)
        checkpoint = folder / "best.pt"
        image = folder / "sample.png"
        Image.new("RGB", (67, 35), (20, 60, 90)).save(image)
        torch.save({"epoch": 20, "config": {"classes": CLASS_NAMES, "num_classes": 4,
                    "image_size": [16, 32], "ignore_index": 255, "base_channels": 2,
                    "loss": "ce_dice"}, "model_state_dict": UNet(base_channels=2).state_dict()}, checkpoint)
        self.spec = {"name": "CNN U-Net CE + Dice", "checkpoint": checkpoint,
                     "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "epoch": 20,
                     "loss": "ce_dice", "image_size": [16, 32],
                     "samples": [{"name": "Sample", "path": image}]}
        self.loader = patch("src.inference.pipeline.load_demo_spec", side_effect=lambda: copy.deepcopy(self.spec))
        self.loader.start()
        self.addCleanup(self.loader.stop)
        cuda = patch("torch.cuda.is_available", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)
        self.app = AppTest.from_file(str(PROJECT_ROOT / "app/streamlit_app.py"), default_timeout=20)

    def test_sample_predict_download_controls_and_alpha_rerun(self) -> None:
        app = self.app.run()
        self.assertFalse(app.exception)
        app.radio[0].set_value("Ảnh mẫu validation").run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("download_button")), 3)
        self.assertEqual(len(app.metric), 2)
        self.assertGreater(app.session_state["prediction"][1].elapsed_seconds, 0)
        before = app.session_state["prediction"][1].model_mask.copy()
        app.slider[0].set_value(0.8).run()
        self.assertTrue((app.session_state["prediction"][1].model_mask == before).all())
        app.radio[0].set_value("Tải ảnh lên").run()
        self.assertEqual(len(app.get("download_button")), 0)

    def test_deployment_model_selector_is_available(self) -> None:
        self.spec["models"] = [
            {"name": "U-Net native", "checkpoint": self.spec["checkpoint"],
             "sha256": self.spec["sha256"], "epoch": 20,
             "loss": "ce_dice", "image_size": [16, 32]},
            {"name": "Fast-SCNN native", "checkpoint": self.spec["checkpoint"],
             "sha256": self.spec["sha256"], "epoch": 20,
             "loss": "ce_dice", "image_size": [16, 32]},
        ]
        app = self.app.run()
        self.assertFalse(app.exception)
        selector = app.selectbox(key="deployment_model")
        self.assertEqual(selector.options, ["U-Net native", "Fast-SCNN native"])

    def test_uploaded_bytes_and_corrupt_upload_use_same_ui_path(self) -> None:
        upload = io.BytesIO(self.spec["samples"][0]["path"].read_bytes())
        with patch("streamlit.file_uploader", return_value=upload):
            app = self.app.run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("download_button")), 3)
        with patch("streamlit.file_uploader", return_value=io.BytesIO(b"invalid PNG")):
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("Không đọc được ảnh", app.error[0].value)
            self.assertEqual(len(app.get("download_button")), 0)
            self.assertNotIn("prediction", app.session_state)

    def test_video_upload_download_and_changed_alpha_hide_previous_result(self) -> None:
        from tests.test_video import encoded_video
        with patch("streamlit.file_uploader", return_value=io.BytesIO(encoded_video())):
            app = self.app.run()
            app.radio[0].set_value("Tải video lên").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("download_button")), 1)
            self.assertEqual(len(app.metric), 3)
            self.assertEqual(app.session_state["video_prediction"][1].frame_count, 3)
            app.slider[0].set_value(0.8).run()
            self.assertEqual(len(app.get("download_button")), 0)
            self.assertNotIn("video_prediction", app.session_state)
            app.button[0].click().run()
            self.assertEqual(len(app.get("download_button")), 1)
        with patch("streamlit.file_uploader", return_value=io.BytesIO(b"broken video")):
            app.run()
            self.assertNotIn("video_prediction", app.session_state)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("Không thể xử lý video", app.error[0].value)
            self.assertEqual(len(app.get("download_button")), 0)

    def test_switching_input_mode_clears_video_and_image_results(self) -> None:
        from tests.test_video import encoded_video
        app = self.app.run()
        app.radio[0].set_value("Ảnh mẫu validation").run()
        app.button[0].click().run()
        self.assertIn("prediction", app.session_state)
        with patch("streamlit.file_uploader", return_value=io.BytesIO(encoded_video())):
            app.radio[0].set_value("Tải video lên").run()
            self.assertNotIn("prediction", app.session_state)
            app.button[0].click().run()
            self.assertIn("video_prediction", app.session_state)
            app.radio[0].set_value("Ảnh mẫu validation").run()
            self.assertNotIn("video_prediction", app.session_state)
            self.assertEqual(len(app.get("download_button")), 0)

    def test_cuda_available_defaults_to_gpu_and_device_change_clears_result(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            app = self.app.run()
            self.assertEqual(app.selectbox(key="inference_device").value, "cuda")
            app.selectbox(key="inference_device").set_value("cpu").run()
            app.radio[0].set_value("Ảnh mẫu validation").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("download_button")), 3)
            app.selectbox(key="inference_device").set_value("cuda").run()
            self.assertNotIn("prediction", app.session_state)
            self.assertEqual(len(app.get("download_button")), 0)

    def test_missing_or_replaced_checkpoint_gives_actionable_error(self) -> None:
        app = self.app.run()
        self.spec["checkpoint"].write_bytes(b"replaced model")
        app.radio[0].set_value("Ảnh mẫu validation").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("SHA-256", app.error[0].value)
        self.spec["checkpoint"] = self.spec["checkpoint"].with_name("missing.pt")
        app.run()
        self.assertFalse(app.exception)
        self.assertIn("Chưa có checkpoint", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
