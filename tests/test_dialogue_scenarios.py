"""用自动生成的照片重放真实终端对话，不依赖在线模型。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from conversation import reply
from tests.offline_dialogue import OfflineDialogueTestCase, TurnIntent
from histogram import analyze_histogram
from image_input import image_info
from photo_workflow import WorkflowState


def make_photo(path: Path, brightness: int, shutter_denominator: int,
               model: str = "NIKON Z 30") -> None:
    exif = Image.Exif()
    exif[33434] = (1, shutter_denominator)  # ExposureTime
    exif[33437] = (18, 10)  # FNumber
    exif[34855] = 50  # ISO
    exif[37386] = (65, 10)  # FocalLength
    exif[272] = model
    Image.new("RGB", (24, 16), (brightness, brightness, brightness)).save(
        path, exif=exif)


class DialogueScenarioTests(OfflineDialogueTestCase):
    def test_offering_dorm_view_without_word_photo_requests_upload_once(self):
        self.intent.side_effect = [TurnIntent("offer_photo", "replace", "拍我的宿舍"),
                                   TurnIntent("offer_photo")]
        state = WorkflowState(goal="在福州拍室内照", topic="exposure",
                              scene_path="previous.jpg", exposure_decision={"status": "hold"})
        with patch("conversation.ask_agent") as planner:
            first, state = reply("我给你看看我的宿舍吧，我想拍我的宿舍", state)
            second, state = reply("我给你看看我宿舍长什么好吧", state)
        for answer in (first, second):
            self.assertIn('/scene "照片完整路径"', answer)
            self.assertLess(len(answer), 85)
            self.assertNotIn("？", answer)
        self.assertIn("宿舍", state.goal)
        self.assertNotIn("福州", state.goal)
        self.assertEqual(state.scene_path, "")
        planner.assert_not_called()

    def test_dorm_photo_offer_uses_short_hint_then_reviews_scene(self):
        self.intent.return_value = TurnIntent("offer_photo")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dorm.jpg"
            make_photo(path, 40, 125)
            state = WorkflowState(goal="我想简简单单拍一张我宿舍的照片")
            hint, state = reply("我把照片发给你看吧", state)
            self.assertIn('/scene "照片完整路径"', hint)
            self.assertNotIn("/exposure-edit", hint)
            self.assertNotIn("/presets", hint)
            self.assertEqual(state.topic, "composition")
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室内\n床铺在画面左侧，整体偏暗"), \
                 patch("conversation.ask_agent", return_value="床铺主体明确，可先整理右侧杂物") as planner, \
                 patch("photo_workflow.ask_agent") as exposure:
                answer, state = reply(f"/scene {path}", state)
        self.assertIn("看图建议：床铺主体明确", answer)
        self.assertFalse(state.pending_photo)
        self.assertEqual(state.last_dialogue_action, "photo_received")
        self.assertNotIn("曝光：", answer)
        self.assertIn("当前拍摄目标", planner.call_args.args[1])
        exposure.assert_not_called()

    def test_planner_repeated_tail_is_trimmed(self):
        self.intent.return_value = TurnIntent("continue", "replace", "拍宿舍")
        state = WorkflowState()
        repeated = ("宿舍这张可以拍得干净舒服。先问一个最影响方案的："
                    "你想让画面以床桌日常为主，还是拍整洁的空间感？"
                    "确认后我给你具体摆位和光线建议。"
                    "以床桌日常为主，还是拍整洁的空间感？"
                    "确认后我给你具体摆位和光线建议。")
        with patch("conversation.ask_agent", return_value=repeated):
            answer, _ = reply("我想拍一张宿舍照片", state)
        self.assertEqual(answer.count("以床桌日常为主"), 1)

    def test_scene_path_followed_immediately_by_question_is_separated(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corridor.jpg"
            make_photo(path, 130, 500)
            state = WorkflowState(goal="拍室内走廊")
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室内\n走廊纵深明显") as vision, \
                 patch("conversation.ask_agent", return_value="纵深感不错，机位再低一点") as planner:
                answer, state = reply(f"/scene {path}你觉得这个走廊怎么样", state)
        self.assertIn("看图建议：纵深感不错", answer)
        self.assertNotIn("曝光：", answer)
        self.assertEqual(state.scene_path, str(path.resolve()))
        self.assertEqual(state.topic, "composition")
        self.assertIn("你觉得这个走廊怎么样", planner.call_args.args[1])
        vision.assert_called_once()

    def test_general_photo_review_uses_visual_feedback_even_for_phone_jpeg(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phone.jpg"
            make_photo(path, 130, 500, model="Phone X")
            state = WorkflowState(goal="拍室内走廊")
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室内\n走廊弧线形成引导线"), \
                 patch("conversation.ask_agent", return_value="弧线好看，左边留白可收一点"):
                answer, state = reply(f"你觉得这个照片怎么样/scene {path}", state)
        self.assertIn("看图建议：弧线好看", answer)
        self.assertNotIn("只接受尼康 Z30", answer)
        self.assertNotIn("曝光：", answer)
        self.assertEqual(state.topic, "composition")

    def test_quoted_path_with_spaces_keeps_following_question(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corridor view.JPG"
            make_photo(path, 130, 500, model="Phone X")
            state = WorkflowState(goal="拍室内走廊")
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室内\n走廊有明显纵深"), \
                 patch("conversation.ask_agent", return_value="纵深感不错") as planner:
                answer, _ = reply(f'/scene "{path}" 这张照片怎么样', state)
        self.assertIn("看图建议：纵深感不错", answer)
        self.assertEqual(planner.call_args.args[1], "这张照片怎么样")

    def test_z30_dark_jpeg_scene_returns_next_shutter_not_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dark.jpg"
            make_photo(path, 40, 1000)
            state = WorkflowState(goal="拍室内空间", topic="exposure")
            observation = ("场景类型：室内\n画面基调：常规\n主体曝光：偏暗\n"
                           "重要高光：无\n主体区域：100,100,900,900\n高光区域：无")
            with patch("photo_workflow.describe_image", return_value=observation), \
                 patch("photo_workflow.ask_agent") as agent:
                answer, state = reply(f"这张太暗了/scene {path}", state)
        self.assertIn("原图参数：", answer)
        self.assertIn("1/1000 秒", answer)
        self.assertIn("1/250 秒", answer)
        self.assertIn("增加约 2.0 EV", answer)
        self.assertNotIn("已另存修图文件", answer)
        self.assertEqual(state.exposure_decision["status"], "increase")
        agent.assert_not_called()

        followup, _ = reply("我试了，还是不够亮", state)
        self.assertIn("调整后新拍的 Z30 原始 JPEG", followup)
        self.assertNotIn("1/250 秒", followup)

    def test_z30_high_key_jpeg_is_not_darkened_to_center_histogram(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "high_key.jpg"
            make_photo(path, 220, 500)
            state = WorkflowState(goal="拍白色静物", topic="exposure")
            observation = ("场景类型：室内\n画面基调：高调\n主体曝光：合适\n"
                           "重要高光：无\n主体区域：100,100,900,900\n高光区域：无")
            with patch("photo_workflow.describe_image", return_value=observation):
                answer, state = reply(f"/scene {path}", state)
        self.assertEqual(state.exposure_decision["status"], "hold")
        self.assertIn("保持本张快门", answer)
        self.assertNotIn("减少约", answer)

    def test_z30_dark_subject_with_clipped_important_highlight_limits_ettr(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "window.jpg"
            make_photo(path, 35, 1000)
            with Image.open(path) as source:
                frame = source.copy()
                exif = source.getexif()
            ImageDraw.Draw(frame).rectangle((0, 0, 6, 15), fill=(255, 255, 255))
            frame.save(path, exif=exif)
            state = WorkflowState(goal="拍室内空间", topic="exposure")
            observation = ("场景类型：室内\n画面基调：常规\n主体曝光：偏暗\n"
                           "重要高光：纯白\n主体区域：350,100,950,900\n"
                           "高光区域：0,0,250,1000")
            with patch("photo_workflow.describe_image", return_value=observation):
                answer, state = reply(f"/scene {path}", state)
        self.assertEqual(state.exposure_decision["status"], "tradeoff")
        self.assertIn("不建议整体向右曝光", answer)
        self.assertNotIn("1/250 秒", answer)

    def test_deictic_composition_without_photo_requests_scene(self):
        state = WorkflowState(goal="拍室外建筑")
        with patch("conversation.ask_agent") as agent:
            answer, state = reply("我这样构图怎么样", state)
        self.assertIn("/scene 照片完整路径", answer)
        self.assertEqual(state.topic, "composition")
        agent.assert_not_called()

    def test_standalone_scene_continues_explicit_composition_topic(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corridor.png"
            Image.new("RGB", (8, 8), (80, 100, 120)).save(path)
            state = WorkflowState(goal="拍室外建筑", topic="composition")
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室外\n走廊居中") as vision, \
                 patch("photo_workflow.ask_agent") as exposure, \
                 patch("conversation.ask_agent", return_value="引导线清晰") as planner:
                answer, state = reply(f"/scene {path}", state)
        self.assertIn("构图：引导线清晰", answer)
        self.assertEqual(state.topic, "composition")
        vision.assert_called_once()
        exposure.assert_not_called()
        planner.assert_called_once()

    def test_explicit_exposure_question_overrides_composition_topic(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corridor.jpg"
            make_photo(path, 120, 1000)
            state = WorkflowState(goal="拍室外建筑", topic="composition")
            with patch("photo_workflow.describe_image",
                       return_value=("场景类型：室外\n走廊居中\n画面基调：常规\n"
                                     "主体曝光：合适\n重要高光：无\n"
                                     "主体区域：100,100,900,900\n高光区域：无")), \
                 patch("photo_workflow.ask_agent") as exposure:
                answer, state = reply(f"这张曝光怎么样/scene {path}", state)
        self.assertIn("曝光：主体亮度可用", answer)
        self.assertEqual(state.topic, "exposure")
        exposure.assert_not_called()

    def test_generated_photos_have_distinct_real_pixels_and_exif(self):
        with tempfile.TemporaryDirectory() as folder:
            dark = Path(folder) / "dark.jpg"
            normal = Path(folder) / "normal.jpg"
            make_photo(dark, 40, 8000)
            make_photo(normal, 145, 600)
            self.assertLess(analyze_histogram(dark)["luminance_percentiles"]["p50"],
                            analyze_histogram(normal)["luminance_percentiles"]["p50"])
            self.assertEqual(image_info(dark)["exif"]["ISOSpeedRatings"], "50")
            self.assertIn("ExposureTime", image_info(normal)["exif"])

    def test_composition_then_new_photo_then_exposure_then_exact_parameters(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "test01.jpg"
            second = Path(folder) / "test02.jpg"
            make_photo(first, 40, 4000)
            make_photo(second, 145, 600)
            state = WorkflowState(goal="拍室外建筑", brief=["拍室外建筑", "这张构图怎么样"],
                                  scene_path=str(first),
                                  scene_observation="场景类型：室外\n上一张走廊偏斜")
            observations = {
                str(first): "场景类型：室外\n本张走廊偏斜",
                str(second): ("场景类型：室外\n本张走廊端平了\n画面基调：常规\n"
                              "主体曝光：合适\n重要高光：无\n"
                              "主体区域：100,100,900,900\n高光区域：无"),
            }

            def observe(path, question):
                self.assertIn("引导线", question)
                return observations[path]

            with patch("photo_workflow.describe_image", side_effect=observe) as vision, \
                 patch("photo_workflow.ask_agent") as exposure, \
                 patch("conversation.ask_agent", return_value="这张更端正，保留走廊引导线") as planner:
                composition, state = reply(f"现在这样呢/scene {first}", state)
                self.assertIn("构图：这张更端正", composition)
                self.assertNotIn("曝光：", composition)
                self.assertIn("上一张走廊偏斜", planner.call_args.kwargs["context"])
                self.assertEqual(exposure.call_count, 0)

                exposure_reply, state = reply(f"这张画面太暗吗/scene {second}", state)
                self.assertIn("曝光：主体亮度可用", exposure_reply)
                self.assertIn("1/600 秒", exposure_reply)
                self.assertIn("ISO 50", exposure_reply)
                self.assertEqual(exposure.call_count, 0)
                self.assertEqual(vision.call_count, 2)
                self.assertEqual(planner.call_count, 1)

                parameters, state = reply("这张的参数是什么", state)
                self.assertIn("test02.jpg", parameters)
                self.assertIn("1/600 秒", parameters)
                self.assertNotIn("1/8000", parameters)
                self.assertEqual(exposure.call_count, 0)
                self.assertEqual(planner.call_count, 1)

    def test_new_project_clears_old_photo_and_exposure(self):
        self.intent.return_value = TurnIntent("continue", "replace", "拍室内照片")
        state = WorkflowState(goal="拍室外建筑", brief=["拍室外建筑"],
                              scene_path="old.jpg", scene_exif={"ExposureTime": "1/8000"},
                              scene_observation="场景类型：室外", exposure="提高曝光")
        with patch("conversation.ask_agent", return_value="先拍一张室内场地照"):
            _, state = reply("我现在想拍室内照片", state)
        self.assertEqual(state.scene_path, "")
        self.assertEqual(state.scene_exif, None)
        self.assertEqual(state.exposure, "")


if __name__ == "__main__":
    unittest.main()
