import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_models import fixture

from slam3r.models import inference_dtype
from slam3r.models.omega import VGGTOmega


class PrecisionTests(unittest.TestCase):
    def test_cuda_precision_uses_native_capability(self):
        for major in (6, 7, 8, 9, 12):
            with (
                self.subTest(major=major),
                patch(
                    "torch.cuda.get_device_capability", return_value=(major, 0)
                ) as capability,
            ):
                expected = torch.bfloat16 if major >= 8 else torch.float16
                self.assertEqual(inference_dtype("cuda:1"), expected)
                capability.assert_called_once_with("cuda:1")

    def test_cpu_does_not_query_cuda(self):
        with patch("torch.cuda.get_device_capability") as capability:
            self.assertEqual(inference_dtype("cpu"), torch.float32)
            capability.assert_not_called()

    def test_da3_fusion_uses_selected_precision(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                model = fixture().eval()
                before = {k: v.clone() for k, v in model.state_dict().items()}
                with patch("slam3r.models.da3.inference_dtype", return_value=dtype):
                    model.fuse_anchor_ffn_input()
                self.assertTrue(
                    all(w.dtype == dtype for w in model.fused_anchor_w12.values())
                )
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, before[key]))

    def test_omega_native_i2p_excludes_emulated_bf16(self):
        model = VGGTOmega.__new__(VGGTOmega)
        torch.nn.Module.__init__(model)
        model.aggregator = Mock(return_value=([torch.zeros(1, 1, 17, 4)], 17))
        model.camera_head = model.dense_head = model.text_alignment_head = None
        images = torch.zeros(1, 1, 3, 16, 16)
        for supported in (True, False):
            with (
                self.subTest(supported=supported),
                patch("torch.cuda.device") as device,
                patch("torch.cuda.is_bf16_supported", return_value=supported) as support,
                patch("torch.autocast") as autocast,
            ):
                model(images)
                device.assert_called_once_with(images.device)
                support.assert_called_once_with(including_emulation=False)
                expected = torch.bfloat16 if supported else torch.float16
                self.assertEqual(autocast.call_args_list[0].kwargs["dtype"], expected)


class StartupHardwareTests(unittest.TestCase):
    def run_startup(self):
        from slam3r.pipeline.slam import _Pipeline

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        args = SimpleNamespace(
            device="cuda:1", replay_fps=None, save_frames=False,
            output=str(Path(directory.name) / "result"),
        )
        reader = Mock(resolution=(504, 280), fps=20)
        reader.has_frame.return_value = True
        return _Pipeline(args, reader).initialize_runtime()

    def test_reports_gpu_memory_and_selected_precision(self):
        for major, label in [(8, "BF16"), (7, "FP16")]:
            with (
                self.subTest(precision=label),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device_count", return_value=2),
                patch("torch.cuda.set_device") as select,
                patch("torch.cuda.get_device_capability", return_value=(major, 0)),
                patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(
                    name="Test GPU", total_memory=24 * 1024**3,
                )),
                patch("slam3r.pipeline.slam.load_model", side_effect=RuntimeError(
                    "stopped before model loading"
                )),
                redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaisesRegex(RuntimeError, "stopped before model loading"):
                    self.run_startup()
                select.assert_called_once_with(torch.device("cuda:1"))
                text = output.getvalue()
                self.assertIn(
                    f"GPU: Test GPU | VRAM: 24.0 GiB | AMP: {label}", text
                )
                self.assertEqual("Native BF16 is unavailable" in text, major < 8)

    def test_missing_cuda_fails_before_selecting_device_or_loading_model(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.set_device") as select,
            patch("slam3r.pipeline.slam.load_model") as load,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                self.run_startup()
            select.assert_not_called()
            load.assert_not_called()

    def test_invalid_device_index_fails_before_selecting_device_or_loading_model(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.set_device") as select,
            patch("slam3r.pipeline.slam.load_model") as load,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "index 1 is out of range"):
                self.run_startup()
            select.assert_not_called()
            load.assert_not_called()
