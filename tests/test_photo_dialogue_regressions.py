"""按真实梅花对话复现：已有原片、曝光问答、曲线、风格修图、路径误粘。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from conversation import reply
from tests.offline_dialogue import OfflineDialogueTestCase, TurnIntent
from photo_editing import EditRecipe
from photo_workflow import WorkflowState
from photo_workflow import describe_exposure_curve, edit_finished_photo


VISUAL = ("场景类型：室外\n两簇花在深色背景前，花瓣高光有纹理。\n"
          "画面基调：低调\n主体曝光：合适\n重要高光：有纹理\n"
          "主体区域：100,100,800,900\n高光区域：800,0,1000,500")


def photo(path: Path, value: int = 47) -> None:
    exif = Image.Exif()
    exif[272] = "NIKON Z 30"
    exif[33434] = (1, 1000)
    exif[33437] = (28, 10)
    exif[34855] = 250
    Image.new("RGB", (80, 60), (value, value, value)).save(path, exif=exif)


class PhotoDialogueRegressionTests(OfflineDialogueTestCase):
    def test_existing_photo_phase_does_not_keep_planning(self):
        self.intent.side_effect = [TurnIntent("continue", "replace", "拍梅花"),
                                   TurnIntent("continue", "refine", "厦门拍梅花"),
                                   TurnIntent(), TurnIntent()]
        state = WorkflowState()
        with patch("conversation.ask_agent", side_effect=["你想在哪拍梅花？", "厦门拍梅花可考虑早晚柔光。"]):
            _, state = reply("我想拍梅花了", state)
            location, state = reply("我在厦门", state)
        self.assertIn("梅花", location)
        self.assertIn("梅花", state.goal)
        already, state = reply("其实我已经有拍好的照片了", state)
        self.assertIn("/scene", already)
        self.assertTrue(state.plan_ready)
        wants_review, state = reply("我想让你帮我看看这张照片有没有修改的空间", state)
        self.assertIn("没看图前我不猜", wants_review)
        self.assertEqual(state.topic, "review")

    def test_scene_then_current_exposure_and_curve_are_distinct_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "blossom.jpg"
            photo(source)
            state = WorkflowState(goal="拍梅花", topic="review", plan_ready=True)
            with patch("photo_workflow.describe_image", return_value=VISUAL) as vision, \
                 patch("conversation.ask_agent", return_value="花朵可保留，局部暗处稍提。") as expert:
                seen, state = reply(f"/scene {source}", state)
                exposure, state = reply("这样照片的曝光是正常的吗", state)
                curve, state = reply("你能分析这张照片的曝光曲线吗", state)
            self.assertIn("看图建议", seen)
            self.assertIn("原片参数：", exposure)
            self.assertIn("曝光可用", exposure)
            self.assertNotIn("下一张检查", exposure)
            self.assertIn("对角线", curve)
            self.assertIn("P01/P50/P99", curve)
            self.assertNotEqual(curve, exposure)
            self.assertEqual(vision.call_count, 1)
            self.assertEqual(expert.call_args.args[0], "post_processing_guide")

    def test_explicit_style_request_edits_cached_photo_instead_of_only_advising(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "blossom.jpg"
            photo(source)
            state = WorkflowState(goal="拍梅花", scene_path=str(source.resolve()),
                                  scene_observation=VISUAL, plan_ready=True)
            with patch("photo_workflow.suggest_recipe",
                       return_value=(EditRecipe(0.2, 0.9, 0.85, -0.05), "花在深背景前")) as recipe, \
                 patch("photo_workflow.ask_agent", return_value="未执行局部提亮。"):
                answer, _ = reply("帮我把这张照片修成日式风格", state)
            self.assertIn("已另存修图文件：", answer)
            self.assertTrue(source.with_name("blossom_edited.jpg").is_file())
            self.assertIn("日式风格", recipe.call_args.args[1])

    def test_repeated_windows_path_is_repaired_when_second_path_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "blossom.jpg"
            photo(source)
            repeated = f"{source.parent}\\{source}"
            state = WorkflowState(goal="拍梅花", topic="review", plan_ready=True)
            with patch("photo_workflow.describe_image", return_value=VISUAL), \
                 patch("conversation.ask_agent", return_value="这张可以轻修。"):
                answer, state = reply(f"/scene {repeated}", state)
            self.assertIn("路径重复", answer)
            self.assertEqual(state.scene_path, str(source.resolve()))

    def test_frustration_does_not_trigger_another_photo_plan(self):
        state = WorkflowState(goal="拍梅花", topic="review")
        with patch("conversation.ask_agent") as expert:
            answer, _ = reply("你是猪头", state)
        self.assertIn("没答到点上", answer)
        self.assertNotIn("花瓣亮度", answer)
        expert.assert_not_called()

    def test_non_z30_curve_does_not_offer_unavailable_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "phone.jpg"
            Image.new("RGB", (80, 60), (47, 47, 47)).save(source)
            with patch("photo_workflow.describe_image") as vision:
                answer = describe_exposure_curve(str(source), WorkflowState(goal="看照片"))
            self.assertIn("未确认是尼康 Z30", answer)
            self.assertIn("不适用", answer)
            vision.assert_not_called()

    def test_edit_note_cannot_ask_for_the_photo_it_just_edited(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "photo.jpg"
            photo(source)
            with patch("photo_workflow.suggest_recipe",
                       return_value=(EditRecipe(0.2, 0.9, 0.85, -0.05), "建筑")), \
                 patch("photo_workflow.ask_agent", return_value="请把 photo.jpg 原片发我，我再处理。"):
                output, notes = edit_finished_photo(str(source), WorkflowState(goal="日式风格"))
            self.assertTrue(output.is_file())
            self.assertNotIn("原片发我", notes)
            self.assertIn("原片已读取", notes)


if __name__ == "__main__":
    unittest.main()
