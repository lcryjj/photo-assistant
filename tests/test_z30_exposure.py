"""Z30 重拍判断：像素统计、机型保护、基调与机身参数换算。"""

import tempfile
import unittest
import json
from pathlib import Path

from PIL import Image, ImageDraw

from exposure_engine import _camera_setting, assess_z30_jpeg, parse_observation
from evaluate_z30 import evaluate, relative_jpeg_ev
from histogram import analyze_histogram, measure_subject
from image_input import image_info


def save_z30(path: Path, left: int, right: int | None = None,
             model: str = "NIKON Z 30", program: int = 1,
             shutter_denominator: int = 1000) -> None:
    exif = Image.Exif()
    exif[272] = model
    exif[33434] = (1, shutter_denominator)
    exif[33437] = (56, 10)
    exif[34855] = 100
    exif[34850] = program
    image = Image.new("RGB", (100, 60), (left, left, left))
    if right is not None:
        for y in range(60):
            for x in range(80, 100):
                image.putpixel((x, y), (right, right, right))
    image.save(path, quality=100, exif=exif)


def observation(tone: str, state: str, highlight: str = "无") -> str:
    return (f"场景类型：室外\n画面基调：{tone}\n主体曝光：{state}\n"
            f"重要高光：{highlight}\n主体区域：0,0,800,1000\n"
            + ("高光区域：800,0,1000,1000" if highlight != "无" else "高光区域：无"))


class Z30ExposureTests(unittest.TestCase):
    def assess(self, path: Path, visual: str) -> tuple[dict, dict]:
        info = image_info(path)
        regions = parse_observation(visual)["regions"]
        metrics = analyze_histogram(path, regions)
        return assess_z30_jpeg(info, metrics, visual), metrics

    def test_dark_subject_without_important_highlights_gets_real_shutter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dark.jpg"
            save_z30(path, 40)
            result, _ = self.assess(path, observation("常规", "偏暗"))
        self.assertEqual(result["status"], "increase")
        self.assertEqual(result["ev"], 2.0)
        self.assertIn("1/250 秒", result["text"])
        self.assertNotIn("后期", result["text"])

    def test_z30_mpo_main_frame_is_valid_exposure_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nikon.JPG"
            save_z30(path, 40)
            visual = observation("常规", "偏暗")
            info = image_info(path)
            info["format"] = "MPO"
            metrics = analyze_histogram(path, parse_observation(visual)["regions"])
            result = assess_z30_jpeg(info, metrics, visual)
        self.assertEqual(result["status"], "increase")
        self.assertIn("1/250 秒", result["text"])

    def test_bright_gray_white_high_key_is_not_forced_left(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "white.jpg"
            save_z30(path, 220)
            result, _ = self.assess(path, observation("高调", "合适"))
        self.assertEqual(result["status"], "hold")
        self.assertEqual(result["ev"], 0.0)
        self.assertIn("不必为了把全图直方图居中", result["text"])

    def test_bright_important_highlight_blocks_global_increase(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contrast.jpg"
            save_z30(path, 35, 255)
            result, metrics = self.assess(path, observation("常规", "偏暗", "纯白"))
        self.assertEqual(result["status"], "tradeoff")
        self.assertEqual(result["ev"], 0.0)
        self.assertLess(metrics["regions"]["subject"]["luminance_percentiles"]["p50"],
                        metrics["regions"]["highlight"]["luminance_percentiles"]["p50"])

    def test_correct_subject_with_clipped_important_highlight_reduces_a_step(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clipped.jpg"
            save_z30(path, 120, 255)
            result, _ = self.assess(path, observation("常规", "合适", "纯白"))
        self.assertEqual(result["status"], "decrease")
        self.assertAlmostEqual(result["ev"], -1 / 3)

    def test_non_z30_and_missing_exif_never_get_invented_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            phone = Path(folder) / "phone.jpg"
            save_z30(phone, 50, model="Phone")
            result, _ = self.assess(phone, observation("常规", "偏暗"))
            self.assertEqual(result["status"], "unsupported")

            no_exif = Path(folder) / "stripped.jpg"
            Image.new("RGB", (100, 60), (50, 50, 50)).save(no_exif)
            result, _ = self.assess(no_exif, observation("常规", "偏暗"))
            self.assertEqual(result["status"], "unsupported")

    def test_invalid_vision_rectangle_is_not_used_as_meter(self):
        parsed = parse_observation("主体曝光：偏暗\n主体区域：900,0,100,1000")
        self.assertEqual(parsed["regions"], {})

    def test_sparse_subject_sample_ignores_dark_background_and_point_moon(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "night_flower.jpg"
            image = Image.new("RGB", (200, 100), (1, 1, 1))
            draw = ImageDraw.Draw(image)
            draw.ellipse((60, 25, 85, 50), fill=(65, 30, 60))
            draw.ellipse((180, 5, 190, 15), fill=(255, 255, 255))
            exif = Image.Exif()
            exif[272] = "NIKON Z 30"
            exif[33434] = (1, 1000)
            exif[33437] = (28, 10)
            exif[34855] = 250
            image.save(path, quality=100, exif=exif)
            visual = ("场景类型：室外\n画面基调：低调\n主体曝光：偏暗\n"
                      "重要高光：纯白\n主体区域：100,100,600,900\n"
                      "主体采样区：340,330,390,420\n"
                      "高光区域：880,0,980,200\n高光区域性质：点光源")
            result, metrics = self.assess(path, visual)
        self.assertLess(metrics["regions"]["subject"]["luminance_percentiles"]["p50"], 6)
        self.assertGreater(metrics["regions"]["subject_sample"]["luminance_percentiles"]["p50"], 20)
        self.assertEqual(result["status"], "increase")
        self.assertGreater(result["ev"], 0)

    def test_subject_sample_outside_subject_is_discarded(self):
        visual = ("主体区域：100,100,600,600\n"
                  "主体采样区：700,700,800,800\n高光区域性质：点光源")
        parsed = parse_observation(visual)
        self.assertNotIn("subject_sample", parsed["regions"])
        self.assertEqual(parsed["highlight_kind"], "点光源")

    def test_sparse_bright_subject_uses_foreground_tail_not_black_median(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sparse.jpg"
            image = Image.new("RGB", (200, 100), (1, 1, 1))
            ImageDraw.Draw(image).rectangle((60, 30, 85, 55), fill=(65, 30, 60))
            image.save(path)
            visual = ("画面基调：低调\n主体曝光：偏暗\n"
                      "主体区域：100,100,600,900\n主体相对背景：更亮")
            labels = parse_observation(visual)
            metrics = analyze_histogram(path, labels["regions"])
            measurement = measure_subject(metrics, labels)
        self.assertIsNotNone(measurement)
        self.assertEqual(measurement["mode"], "bright")
        self.assertGreater(measurement["percentile"], 90)
        self.assertGreater(measurement["code"], 20)

    def test_a_mode_changes_compensation_not_claimed_manual_shutter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "aperture.jpg"
            save_z30(path, 80, program=3)
            result, _ = self.assess(path, observation("常规", "偏暗"))
        self.assertIn("A 档", result["text"])
        self.assertIn("曝光补偿", result["text"])
        self.assertIn("若改用 M 档", result["text"])

    def test_slow_shutter_recommendation_offers_handheld_alternatives(self):
        exif = {"ExposureTime": "(1, 80)", "FNumber": "11", "ISOSpeedRatings": "2000",
                "FocalLength": "38", "ExposureProgram": "1"}
        advice = _camera_setting(exif, 5 / 3)
        self.assertIn("1/25 秒", advice)
        self.assertIn("不宜直接手持", advice)
        self.assertIn("不报具体更大光圈", advice)
        self.assertIn("ISO 约", advice)

    def test_kit_zoom_wide_end_never_suggests_impossible_aperture(self):
        exif = {"ExposureTime": "(1, 125)", "FNumber": "6.3",
                "ISOSpeedRatings": "3200", "FocalLength": "16",
                "ExposureProgram": "1", "LensModel": "NIKKOR Z DX 16-50mm f/3.5-6.3 VR",
                "LensSpecification": "(16.0, 50.0, 3.5, 6.3)"}
        advice = _camera_setting(exif, 2)
        self.assertIn("最大 f/3.5", advice)
        self.assertIn("光圈开到 f/3.5，ISO 约 4000", advice)
        self.assertNotIn("f/3.2", advice)
        self.assertIn("开启镜头 VR", advice)

    def test_variable_zoom_middle_focal_does_not_guess_maximum(self):
        exif = {"ExposureTime": "(1, 125)", "FNumber": "8",
                "ISOSpeedRatings": "800", "FocalLength": "30",
                "ExposureProgram": "1", "LensModel": "NIKKOR Z DX 16-50mm f/3.5-6.3 VR",
                "LensSpecification": "(16.0, 50.0, 3.5, 6.3)"}
        advice = _camera_setting(exif, 2)
        self.assertIn("无法从 EXIF 确认 30 mm 的最大光圈", advice)
        self.assertNotIn("光圈开到", advice)

    def test_labeled_bracket_evaluation_reports_ev_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, reference = root / "under.jpg", root / "chosen.jpg"
            save_z30(source, 40, shutter_denominator=1000)
            save_z30(reference, 120, shutter_denominator=250)
            self.assertAlmostEqual(relative_jpeg_ev(image_info(source)["exif"],
                                                     image_info(reference)["exif"]), 2.0)
            manifest = root / "cases.json"
            manifest.write_text(json.dumps([{"input": "under.jpg",
                                             "reference": "chosen.jpg",
                                             "observation": observation("常规", "偏暗")}],
                                           ensure_ascii=False), encoding="utf-8")
            report = evaluate(manifest)
        self.assertEqual(report["scored"], 1)
        self.assertEqual(report["within_1_ev"], 1)


if __name__ == "__main__":
    unittest.main()
