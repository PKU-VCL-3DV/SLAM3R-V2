import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import yaml

import infer
from slam3r.utils.image import select_resolution


class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.candidates = {
            model: yaml.safe_load((root / "configs" / f"{model}.yaml").read_text())[
                "resolutions"
            ]
            for model in ["da3_giant", "vggt_omega"]
        }

    def test_every_training_size_and_orientation(self):
        for model, sizes in self.candidates.items():
            for size in sizes:
                with self.subTest(model=model, size=size):
                    self.assertEqual(select_resolution(size, sizes), tuple(size))
                    self.assertEqual(
                        select_resolution(size[::-1], sizes), tuple(size[::-1])
                    )
                    patch_size = 14 if model == "da3_giant" else 16
                    self.assertTrue(all(side % patch_size == 0 for side in size))

    def test_common_camera_aspect_ratios(self):
        cases = [
            ((1920, 1080), (504, 280), (512, 288)),
            ((1080, 1920), (280, 504), (288, 512)),
            ((640, 480), (504, 392), (480, 368)),
            ((480, 640), (392, 504), (368, 480)),
            ((1000, 1000), (504, 504), (416, 416)),
            ((801, 599), (504, 392), (480, 368)),
            ((752, 480), (504, 322), (512, 320)),
            ((3, 2), (504, 336), (512, 336)),
            ((4096, 1), (504, 252), (512, 288)),
        ]
        for original, da3, omega in cases:
            with self.subTest(original=original):
                self.assertEqual(
                    select_resolution(original, self.candidates["da3_giant"]), da3
                )
                self.assertEqual(
                    select_resolution(original, self.candidates["vggt_omega"]), omega
                )

    def test_tie_uses_first_training_size(self):
        self.assertEqual(
            select_resolution((3, 2), [(504, 504), (504, 252)]), (504, 504)
        )

    def test_selection_uses_configured_candidates(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((root / "configs/da3_giant.yaml").read_text())
            config["resolutions"] = [[504, 504], [504, 252]]
            path = Path(directory) / "subset.yaml"
            path.write_text(yaml.safe_dump(config))
            args = infer.parse_args(
                [
                    "--model",
                    str(path),
                    "--input",
                    directory,
                    "--output",
                    str(Path(directory) / "new"),
                ]
            )
            self.assertEqual(
                select_resolution((1920, 1080), args.resolutions), (504, 252)
            )

    def test_invalid_candidate_lists_are_rejected(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((root / "configs/da3_giant.yaml").read_text())
            path = Path(directory) / "invalid.yaml"
            for candidates in [[], [[503, 392]], [[504, 0]], [[280, 504]], [504, 392]]:
                with self.subTest(candidates=candidates):
                    config["resolutions"] = candidates
                    path.write_text(yaml.safe_dump(config))
                    with (
                        contextlib.redirect_stderr(io.StringIO()),
                        self.assertRaises(SystemExit),
                    ):
                        infer.parse_args(
                            [
                                "--model",
                                str(path),
                                "--input",
                                directory,
                                "--output",
                                str(Path(directory) / "new"),
                            ]
                        )

    def test_cli_has_no_fixed_resolution(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            for model in self.candidates:
                config = root / "configs" / f"{model}.yaml"
                self.assertNotIn("resolution", yaml.safe_load(config.read_text()))
                args = [
                    "--model",
                    str(config),
                    "--input",
                    directory,
                    "--output",
                    str(Path(directory) / "new"),
                ]
                self.assertFalse(hasattr(infer.parse_args(args), "resolution"))
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    infer.parse_args(args + ["--resolution", "504", "280"])

    def test_config_cannot_override_automatic_selection(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config = yaml.safe_load((root / "configs/da3_giant.yaml").read_text())
            config["resolution"] = [504, 392]
            path = Path(directory) / "fixed.yaml"
            path.write_text(yaml.safe_dump(config))
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                infer.parse_args(
                    [
                        "--model",
                        str(path),
                        "--input",
                        directory,
                        "--output",
                        str(Path(directory) / "new"),
                    ]
                )


if __name__ == "__main__":
    unittest.main()
