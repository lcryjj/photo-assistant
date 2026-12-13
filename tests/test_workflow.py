"""验证分阶段交接，不调用外部模型。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from conversation import reply
from tests.offline_dialogue import OfflineDialogueTestCase, TurnIntent
from exposure_math import shutter_step_reference
from image_input import capture_parameters
from knowledge_base.exposure_control import PROMPT as EXPOSURE_PROMPT
from orchestrator import is_project_request, needs_brief, plan_project
from photo_workflow import WorkflowState, _scene_type, analyze_scene, edit_finished_photo, start_project
from photo_editing import EditRecipe


def z30_photo(path: Path, level: int = 60) -> None:
    exif = Image.Exif()
    exif[272] = "NIKON Z 30"
    exif[33434] = (1, 1000)
    exif[33437] = (56, 10)
    exif[34855] = 100
    exif[34850] = 1
    Image.new("RGB", (32, 24), (level, level, level)).save(path, exif=exif)


Z30_DARK_OBSERVATION = ("场景类型：室内\n画面基调：常规\n主体曝光：偏暗\n"
                        "重要高光：无\n主体区域：100,100,900,900\n高光区域：无")


class WorkflowTests(OfflineDialogueTestCase):
    def test_scene_type_falls_back_when_vision_omits_label(self):
        self.assertEqual(_scene_type("这张是室内参考图，不是海边现场照。"), "indoor")

    def test_vague_seaside_request_asks_brief_questions_first(self):
        request = "我想拍摄一组海边人像"
        self.assertTrue(is_project_request(request))
        self.assertTrue(needs_brief(request))
        with patch("photo_workflow.plan_project", return_value="喜欢清新还是故事感？") as planner:
            state = start_project(request)
        self.assertFalse(state.plan_ready)
        self.assertEqual(state.plan, "")
        self.assertIn("故事感", state.intake_prompt)
        planner.assert_called_once()

    def test_indoor_two_turns_wait_for_photo(self):
        self.intent.side_effect = [TurnIntent("continue", "replace", "拍室内照片"),
                                   TurnIntent("continue", "refine", "室内灯光拍照，相机是尼康的z30")]
        state = WorkflowState()
        with patch("conversation.ask_agent", side_effect=[
            "你想拍人物、物品还是房间？",
            "先用现有灯试拍一张，再按画面微调。",
        ]) as planner:
            first, state = reply("我要拍一张室内的照片", state, [])
            second, state = reply(
                "只是想拍一张单纯的室内照片，光源是室内灯光，相机是尼康的z30",
                state, [{"role": "user", "content": "我要拍一张室内的照片"},
                        {"role": "assistant", "content": first}],
            )
        self.assertIn("人物", first)
        self.assertIn("现有灯", second)
        self.assertNotIn("ISO", second)
        self.assertFalse(state.plan_ready)
        self.assertIn("尼康的z30", state.goal)
        self.assertEqual(planner.call_count, 2)
        self.assertTrue(all(call.args[0] == "shooting_plan_design"
                            for call in planner.call_args_list))

    def test_new_beach_question_reaches_planner(self):
        self.intent.side_effect = [TurnIntent("continue", "replace", goal)
                                   for goal in ("拍室内照片", "拍室外照片", "海边拍人像")]
        state = WorkflowState()
        with patch("conversation.ask_agent", side_effect=[
            "想拍什么主体？", "想拍什么主体？",
            "建议日落前一小时到海边，先踩点再拍。具体钟点看日期和地点。",
        ]) as planner:
            _, state = reply("我想拍一张室内照片", state, [])
            _, state = reply("我想拍一张室外照片", state, [])
            answer, state = reply("我想在海边拍人像，你觉得几点去好", state, [])
        self.assertTrue(is_project_request("我想在海边拍人像，你觉得几点去好"))
        self.assertIn("日落前", answer)
        self.assertNotIn("室内", state.goal)
        self.assertEqual(planner.call_count, 3)

    def test_terminal_photo_help_never_calls_model(self):
        self.intent.return_value = TurnIntent("upload_help")
        state = WorkflowState(goal="拍室内照")
        with patch("conversation.ask_agent") as agent:
            answer, state = reply("我该把照片放在哪个文件夹里", state, [])
            followup, state = reply("我们这是终端，没法发照片给你", state, [])
        self.assertIn('/scene "照片完整路径"', answer)
        self.assertIn("不能直接上传", followup)
        agent.assert_not_called()

    def test_switch_project_discards_old_scene_context(self):
        self.intent.side_effect = [TurnIntent("continue", "replace", goal)
                                   for goal in ("拍海边人像", "拍室内照")]
        state = WorkflowState()
        with patch("conversation.ask_agent", side_effect=["海边建议", "室内建议"]) as agent:
            _, state = reply("我想拍一张海边人像", state, [])
            state.exposure = "海边曝光"
            _, state = reply("我现在想拍室内照了", state, [])
        self.assertIn("室内", state.goal)
        self.assertEqual(state.exposure, "")
        self.assertNotIn("海边", agent.call_args_list[1].kwargs["context"])

    def test_mismatched_scene_does_not_call_experts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.png"
            Image.new("RGB", (8, 8), (80, 100, 120)).save(path)
            state = WorkflowState(goal="拍一张海边人像", plan_ready=False)
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室内\n灰色推拉门和桌子") as vision, \
                 patch("photo_workflow.ask_agent") as expert:
                answer, state = reply(f"/scene {path}", state, [])
        self.assertIn("室内照片", answer)
        self.assertIn("当前项目是室外", answer)
        self.assertEqual(state.exposure, "")
        vision.assert_called_once()
        expert.assert_not_called()

    def test_switch_then_indoor_scene_uses_only_current_project(self):
        self.intent.side_effect = [TurnIntent("continue", "replace", "拍室内照"), TurnIntent()]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "room.jpg"
            z30_photo(path)
            state = WorkflowState(goal="拍海边人像", brief=["拍海边人像"])
            with patch("conversation.ask_agent", return_value="室内建议"), \
                 patch("photo_workflow.describe_image",
                       return_value=Z30_DARK_OBSERVATION), \
                 patch("photo_workflow.ask_agent", return_value="室内构图") as expert:
                _, state = reply("我现在想拍室内照了", state, [])
                _, state = reply("光源主要靠室内灯光", state, [])
                answer, state = reply(f"/scene {path}", state, [])
        self.assertIn("快门调到", answer)
        self.assertNotIn("海边", state.goal)
        self.assertIn("室内灯光", expert.call_args_list[0].args[1])
        self.assertEqual([call.args[0] for call in expert.call_args_list],
                         ["shooting_plan_design"])
        self.assertEqual(state.scene_path, str(path.resolve()))

    def test_brief_question_uses_planner_without_kb_dump(self):
        with patch("orchestrator.ask_agent", return_value="建议日落前到达。") as agent:
            answer = plan_project("我想在海边拍人像，你觉得几点去好", [])
        self.assertIn("日落前", answer)
        self.assertEqual(agent.call_args.args[0], "shooting_plan_design")
        self.assertFalse(agent.call_args.kwargs["use_kb"])

    def test_project_starts_with_plan_only(self):
        answers = ["S01", "S01 S02 S03"]
        with patch("orchestrator.ask_agent", side_effect=answers) as agent:
            plan = plan_project("拍一组森系写真，出3张成片", [])
        self.assertEqual(plan, "S01 S02 S03")
        self.assertEqual(agent.call_count, 2)
        self.assertTrue(all(call.args[0] == "shooting_plan_design"
                            for call in agent.call_args_list))
        self.assertFalse(is_project_request("主图尺寸是多少？"))

    def test_scene_uses_deterministic_z30_exposure_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.jpg"
            z30_photo(path)
            state = WorkflowState(goal="拍一组森系写真", plan="S01 林间全身")
            with patch("photo_workflow.describe_image", return_value=Z30_DARK_OBSERVATION), \
                 patch("photo_workflow.ask_agent") as agent:
                exposure = analyze_scene(str(path), state)
        self.assertIn("快门调到", exposure)
        self.assertEqual(state.exposure_decision["status"], "increase")
        agent.assert_not_called()
        self.assertEqual(state.exposure, exposure)

    def test_exposure_followup_reuses_measured_decision(self):
        state = WorkflowState(goal="户外风光", scene_path="G:\\photo\\scene.jpg",
                              scene_histogram="P50 52", exposure="先试拍",
                              exposure_decision={"status": "increase", "text": "快门改为 1/500 秒"})
        with patch("conversation.ask_agent") as agent:
            answer, state = reply("这张照片曝光不足，怎么调整？", state, [])
        self.assertEqual(answer, "快门改为 1/500 秒")
        agent.assert_not_called()

    def test_current_photo_parameters_are_read_from_exif_not_guessed(self):
        state = WorkflowState(goal="拍建筑", scene_path="G:\\photo\\test02.jpg",
                              scene_exif={"ExposureTime": "0.0005"})
        actual = {"ExposureTime": "0.00165817", "FNumber": "1.62",
                  "ISOSpeedRatings": "50", "FocalLength": "6.55"}
        with patch("conversation.image_info", return_value={"exif": actual}) as reader, \
             patch("conversation.ask_agent") as agent:
            answer, _ = reply("这张的参数是什么", state)
        self.assertIn("test02.jpg", answer)
        self.assertIn("1/603 秒", answer)
        self.assertIn("f/1.62", answer)
        self.assertIn("ISO 50", answer)
        self.assertNotIn("1/2000", answer)
        reader.assert_called_once_with(state.scene_path)
        agent.assert_not_called()

    def test_missing_exif_parameters_are_not_invented(self):
        self.assertIn("不能准确反推", capture_parameters({}))

    def test_inline_scene_command_is_analyzed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new.jpg"
            path.touch()
            state = WorkflowState(goal="拍建筑", exposure="旧照片用 1/8000 秒")
            with patch("conversation.analyze_scene", return_value="本张曝光正常") as scene, \
                 patch("conversation.ask_agent") as agent:
                answer, state = reply(f"现在这样呢/scene {path}", state)
        self.assertIn("已分析 new.jpg", answer)
        self.assertIn("现在这样呢", state.brief)
        scene.assert_called_once_with(str(path), state)
        agent.assert_not_called()

    def test_inline_scene_continues_composition_question_using_new_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test01.png"
            Image.new("RGB", (8, 8), (80, 100, 120)).save(path)
            state = WorkflowState(
                goal="拍建筑", brief=["拍建筑", "不是，我这样构图怎么样"],
                scene_path="G:\\photo\\test00.jpg",
                scene_observation="上一张：走廊居中，栏杆水平",
                exposure="上一张曝光正常",
            )
            with patch("photo_workflow.describe_image",
                       return_value="场景类型：室外\n新照片：走廊明显倾斜") as vision, \
                 patch("photo_workflow.ask_agent") as exposure_agent, \
                 patch("conversation.ask_agent", return_value="引导线有效，手机稍微端平") as planner:
                answer, state = reply(f"现在这样呢/scene {path}", state)
        self.assertIn("构图：引导线有效", answer)
        self.assertNotIn("曝光：", answer)
        self.assertIn("新照片：走廊明显倾斜", planner.call_args.kwargs["context"])
        self.assertIn("上一张：走廊居中", planner.call_args.kwargs["context"])
        self.assertEqual(state.scene_path, str(path.resolve()))
        self.assertEqual(state.exposure, "")
        vision.assert_called_once()
        exposure_agent.assert_not_called()

    def test_shutter_followup_uses_existing_z30_decision(self):
        state = WorkflowState(goal="拍建筑", scene_path="G:\\photo\\test02.jpg",
                              exposure_decision={"status": "hold", "text": "维持现有快门"})
        with patch("conversation.ask_agent") as agent:
            answer, _ = reply("我不想调曝光补偿，快门怎么设置？", state)
        self.assertEqual(answer, "维持现有快门")
        agent.assert_not_called()

    def test_z30_agent_excludes_phone_and_postprocessing(self):
        self.assertIn("具体照片的下一张拍摄参数只服务于 Z30 直出 JPEG", EXPOSURE_PROMPT)
        self.assertIn("不给后期滑块", EXPOSURE_PROMPT)

    def test_general_z30_exposure_question_reads_dedicated_reference(self):
        state = WorkflowState(goal="拍建筑")
        with patch("conversation.ask_agent", return_value="Z30 有矩阵、点测光等模式") as agent:
            answer, _ = reply("尼康 Z30 有什么测光模式？", state)
        self.assertIn("点测光", answer)
        self.assertEqual(agent.call_args.args[0], "exposure_control")
        self.assertFalse(agent.call_args.kwargs["use_kb"])
        self.assertIn("尼康 Z30 测光模式", EXPOSURE_PROMPT)

    def test_shutter_ev_math_uses_current_exif_not_model(self):
        answer = shutter_step_reference({"ExposureTime": "(1, 8000)"})
        self.assertIn("本张 1/8000 秒", answer)
        self.assertIn("+1 EV≈1/4000 秒", answer)
        self.assertIn("+2 EV≈1/2000 秒", answer)
        self.assertIn("+3 EV≈1/1000 秒", answer)
        self.assertIn("不是自动推荐目标", answer)
        self.assertIn("不能给绝对快门值", shutter_step_reference({}))

    def test_finished_photo_creates_new_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "original.png"
            Image.new("RGB", (8, 8), (80, 100, 120)).save(source)
            original_bytes = source.read_bytes()
            state = WorkflowState(goal="柔和森系", plan="S01")
            with patch("photo_workflow.suggest_recipe",
                       return_value=(EditRecipe(exposure_ev=0.5), "人像")), \
                 patch("photo_workflow.ask_agent", return_value="全局调色已规划"):
                result, _ = edit_finished_photo(str(source), state)
            self.assertTrue(result.is_file())
            self.assertNotEqual(result.read_bytes(), original_bytes)
            self.assertEqual(source.read_bytes(), original_bytes)

    def test_edit_reports_measured_output_after_file_is_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bright.png"
            Image.new("RGB", (8, 8), (220, 220, 220)).save(source)

            def verify_after_save(agent_id, question, **kwargs):
                self.assertEqual(agent_id, "post_processing_guide")
                self.assertTrue((Path(folder) / "bright_edited.png").is_file())
                self.assertIn("输出直方图", kwargs["context"])
                return "局部处理尚未执行"

            with patch("photo_workflow.suggest_recipe",
                       return_value=(EditRecipe(exposure_ev=2), "亮墙")), \
                 patch("photo_workflow.ask_agent", side_effect=verify_after_save):
                output, notes = edit_finished_photo(str(source), WorkflowState(goal="提亮"))
            self.assertTrue(output.is_file())
            self.assertIn("P50 220→255", notes)
            self.assertIn("近白区域明显增加", notes)
            self.assertIn("局部处理尚未执行", notes)

    def test_edit_still_returns_output_when_text_model_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "photo.png"
            Image.new("RGB", (8, 8), (80, 80, 80)).save(source)
            with patch("photo_workflow.suggest_recipe",
                       return_value=(EditRecipe(exposure_ev=0.5), "照片")), \
                 patch("photo_workflow.ask_agent", side_effect=RuntimeError("离线")):
                output, notes = edit_finished_photo(str(source), WorkflowState(goal="提亮"))
            self.assertTrue(output.is_file())
            self.assertIn("文字建议未生成", notes)
            self.assertIn("文件仍已保存", notes)


if __name__ == "__main__":
    unittest.main()
