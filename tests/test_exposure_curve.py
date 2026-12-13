"""自动曝光曲线：真实像素、Z30 入口和不可恢复场景。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops

from conversation import reply
from tests.offline_dialogue import OfflineDialogueTestCase
from exposure_curve.engine import _monotone_curve, code_ev_error
from histogram import analyze_histogram
from photo_workflow import WorkflowState, correct_exposure_photo


OBS_DARK = ("场景类型：室外\n画面基调：常规\n主体曝光：偏暗\n"
            "重要高光：有纹理\n主体区域：0,0,700,1000\n"
            "高光区域：700,0,1000,1000")
OBS_BRIGHT = OBS_DARK.replace("主体曝光：偏暗", "主体曝光：偏亮")


def save_scene(path: Path, subject: int, highlight: int, model: str = "NIKON Z 30") -> None:
    width, height = 256, 128
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    for x in range(width):
        value = subject + (x % 11) - 5 if x < 179 else highlight + (x % 7) - 3
        pixels[:, x, :] = max(0, min(255, value))
    exif = Image.Exif()
    exif[272] = model
    exif[33434] = (1, 500)
    exif[33437] = (56, 10)
    exif[34855] = 100
    Image.fromarray(pixels, "RGB").save(path, quality=100, exif=exif)


class ExposureCurveTests(OfflineDialogueTestCase):
    def test_scene_retries_once_when_vision_sample_is_background(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "night.jpg"
            pixels = np.full((128, 256, 3), 1, dtype=np.uint8)
            pixels[40:70, 80:110] = (65, 30, 60)
            exif = Image.Exif()
            exif[272] = "NIKON Z 30"
            exif[33434] = (1, 1000)
            exif[33437] = (28, 10)
            exif[34855] = 250
            Image.fromarray(pixels, "RGB").save(source, quality=100, exif=exif)
            common = ("场景类型：室外\n画面基调：低调\n主体曝光：偏暗\n"
                      "重要高光：无\n主体区域：100,100,700,800\n"
                      "主体相对背景：更亮\n高光区域：无\n高光区域性质：无\n")
            bad = common + "主体采样区：400,650,450,720"
            good = common + "主体采样区：340,350,390,490"
            state = WorkflowState(goal="拍夜景花朵", plan_ready=True)
            with patch("photo_workflow.describe_image", side_effect=[bad, good]) as vision:
                answer, state = reply(f"/scene {source}", state)
            self.assertEqual(vision.call_count, 2)
            self.assertIn("主体偏暗", answer)
            self.assertEqual(state.scene_observation, good)
            self.assertEqual(state.exposure_decision["status"], "increase")

    def test_sparse_night_subject_uses_sample_and_keeps_point_light(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "night.jpg"
            pixels = np.full((128, 256, 3), 1, dtype=np.uint8)
            pixels[40:70, 80:110] = (65, 30, 60)
            pixels[5:15, 230:240] = (255, 255, 255)
            exif = Image.Exif()
            exif[272] = "NIKON Z 30"
            exif[33434] = (1, 1000)
            exif[33437] = (28, 10)
            exif[34855] = 250
            Image.fromarray(pixels, "RGB").save(source, quality=100, exif=exif)
            visual = ("场景类型：室外\n画面基调：低调\n主体曝光：偏暗\n"
                      "重要高光：纯白\n主体区域：100,100,700,800\n"
                      "主体采样区：340,350,390,490\n"
                      "高光区域：880,0,980,160\n高光区域性质：点光源")
            state = WorkflowState(goal="拍夜景花朵", scene_path=str(source.resolve()),
                                  scene_observation=visual, plan_ready=True)
            output, notes = correct_exposure_photo(str(source), state)
            boxes = {"subject_sample": (340, 350, 390, 490)}
            before = analyze_histogram(source, boxes)
            after = analyze_histogram(output, boxes)
            self.assertGreater(
                after["regions"]["subject_sample"]["luminance_percentiles"]["p50"],
                before["regions"]["subject_sample"]["luminance_percentiles"]["p50"])
            self.assertLessEqual(after["near_white_percent"], before["near_white_percent"] + 1)
            self.assertIn("±1 EV", notes)

    def test_dark_z30_scene_gets_curve_and_real_file_without_blowing_highlights(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "dark.jpg"
            save_scene(source, subject=40, highlight=225)
            original = source.read_bytes()
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_DARK, plan_ready=True)
            with patch("photo_workflow.describe_image") as vision:
                output, notes = correct_exposure_photo(str(source), state)
            vision.assert_not_called()
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(output.is_file())
            curve = output.with_suffix(".curve.json")
            self.assertTrue(curve.is_file())
            record = json.loads(curve.read_text(encoding="utf-8"))
            self.assertEqual(record["type"], "auto_exposure_luminance_curve")
            with Image.open(output) as rendered, Image.open(source) as original_image:
                self.assertEqual(rendered.getexif().get(272), "NIKON Z 30")
                self.assertIsNotNone(ImageChops.difference(original_image, rendered).getbbox())
            before = analyze_histogram(source, {"subject": (0, 0, 700, 1000)})
            after = analyze_histogram(output, {"subject": (0, 0, 700, 1000)})
            original_p50 = before["regions"]["subject"]["luminance_percentiles"]["p50"]
            new_p50 = after["regions"]["subject"]["luminance_percentiles"]["p50"]
            self.assertGreater(new_p50, original_p50)
            self.assertLessEqual(abs(code_ev_error(new_p50, 120)), 1.0)
            self.assertLessEqual(after["near_white_percent"], before["near_white_percent"] + 1)
            self.assertIn("±1 EV", notes)

    def test_bright_z30_scene_is_darkened_and_curve_is_monotone(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bright.jpg"
            save_scene(source, subject=205, highlight=245)
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_BRIGHT, plan_ready=True)
            output, _ = correct_exposure_photo(str(source), state)
            before = analyze_histogram(source, {"subject": (0, 0, 700, 1000)})
            after = analyze_histogram(output, {"subject": (0, 0, 700, 1000)})
            self.assertLess(after["regions"]["subject"]["luminance_percentiles"]["p50"],
                            before["regions"]["subject"]["luminance_percentiles"]["p50"])
            points = json.loads(output.with_suffix(".curve.json").read_text(encoding="utf-8"))["points_0_255"]
            self.assertEqual(points, sorted(points))
            self.assertGreaterEqual(float(np.diff(_monotone_curve(tuple(map(tuple, points)))).min()), -1e-6)
            final_p50 = after["regions"]["subject"]["luminance_percentiles"]["p50"]
            self.assertLessEqual(abs(code_ev_error(final_p50, 140)), 1.0)

    def test_chat_command_uses_exposure_assistant_not_post_processing(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scene.jpg"
            save_scene(source, subject=45, highlight=220)
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_DARK, plan_ready=True)
            with patch("photo_workflow.describe_image") as vision, \
                 patch("conversation.ask_agent") as agent:
                answer, _ = reply(f"/exposure-edit {source}", state)
            self.assertIn("已另存曝光修正版", answer)
            vision.assert_not_called()
            agent.assert_not_called()

    def test_natural_request_after_scene_uses_current_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scene.jpg"
            save_scene(source, subject=50, highlight=220)
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_DARK, plan_ready=True)
            with patch("photo_workflow.describe_image") as vision:
                answer, _ = reply("帮我把这张曝光调正常", state)
            self.assertIn("已另存曝光修正版", answer)
            vision.assert_not_called()

    def test_recent_exposure_result_is_brightened_again_on_request(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scene.jpg"
            save_scene(source, subject=50, highlight=220)
            original = source.read_bytes()
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_DARK, plan_ready=True,
                                  exposure_decision={"status": "increase", "text": "旧重拍建议"})
            answer, state = reply("你能直接帮我矫正曝光吗", state)
            self.assertIn("已另存曝光修正版", answer)
            first = Path(state.last_exposure_output)
            first_bytes = first.read_bytes()
            before = analyze_histogram(first)["luminance_percentiles"]["p50"]
            with patch("photo_workflow.describe_image") as vision:
                answer, state = reply("不够亮啊，能不能再调亮一点", state)
            second = Path(state.last_exposure_output)
            self.assertIn("已另存更亮的版本", answer)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), first_bytes)
            self.assertEqual(source.read_bytes(), original)
            self.assertGreater(analyze_histogram(second)["luminance_percentiles"]["p50"], before)
            self.assertEqual(json.loads(second.with_suffix(".curve.json").read_text(
                encoding="utf-8"))["source"], str(first))
            vision.assert_not_called()

    def test_explicit_brightening_works_when_subject_is_acceptable(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "good.jpg"
            save_scene(source, subject=100, highlight=180)
            visual = OBS_DARK.replace("主体曝光：偏暗", "主体曝光：合适")
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=visual, plan_ready=True,
                                  exposure_decision={"status": "hold", "text": "曝光可用"})
            answer, state = reply("能不能再调亮一点", state)
            self.assertIn("已另存更亮的版本", answer)
            result = Path(state.last_exposure_output)
            self.assertGreater(analyze_histogram(result)["luminance_percentiles"]["p50"],
                               analyze_histogram(source)["luminance_percentiles"]["p50"])

    def test_retake_feedback_without_edit_still_requests_new_photo(self):
        state = WorkflowState(goal="拍室外建筑", scene_path="original.jpg",
                              exposure_decision={"status": "increase", "text": "旧建议"})
        answer, _ = reply("我试了，还是不够亮", state)
        self.assertIn("新拍的 Z30 原始 JPEG", answer)

    def test_changed_file_at_same_path_is_observed_again(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scene.jpg"
            save_scene(source, subject=205, highlight=245)
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_signature=(0, 0),
                                  scene_observation=OBS_DARK, plan_ready=True)
            with patch("photo_workflow.describe_image", return_value=OBS_BRIGHT) as vision:
                output, _ = correct_exposure_photo(str(source), state)
            self.assertTrue(output.is_file())
            vision.assert_called_once()

    def test_unknown_or_non_z30_input_does_not_emit_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "phone.jpg"
            save_scene(source, subject=40, highlight=220, model="Phone")
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=OBS_DARK, plan_ready=True)
            with self.assertRaisesRegex(ValueError, "Z30"):
                correct_exposure_photo(str(source), state)
            self.assertEqual(list(Path(folder).glob("*curve*")), [])

    def test_subject_already_acceptable_is_not_forced_to_middle_gray(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "white.jpg"
            save_scene(source, subject=220, highlight=245)
            observation = OBS_DARK.replace("画面基调：常规", "画面基调：高调").replace(
                "主体曝光：偏暗", "主体曝光：合适")
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=observation, plan_ready=True)
            with self.assertRaisesRegex(ValueError, "曝光已可用"):
                correct_exposure_photo(str(source), state)
            self.assertEqual(list(Path(folder).glob("*curve*")), [])

    def test_explicit_curve_command_on_good_exposure_is_friendly(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "good.jpg"
            save_scene(source, subject=100, highlight=180)
            visual = OBS_DARK.replace("主体曝光：偏暗", "主体曝光：合适")
            state = WorkflowState(goal="拍室外建筑", scene_path=str(source.resolve()),
                                  scene_observation=visual, plan_ready=True)
            answer, _ = reply(f"/exposure-edit {source}", state)
            self.assertIn("再调亮一点", answer)
            self.assertIn("未生成新文件", answer)
            self.assertEqual(list(Path(folder).glob("*curve*")), [])


if __name__ == "__main__":
    unittest.main()
