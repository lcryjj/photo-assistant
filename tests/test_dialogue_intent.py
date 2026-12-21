"""对话状态机与意图服务契约；无网络、无实际修图。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import AuthenticationError

from conversation import reply
from dialogue_intent import IntentError, TurnIntent, interpret_turn, parse_intent
from photo_workflow import WorkflowState
from tests.offline_dialogue import OfflineDialogueTestCase


class IntentContractTests(unittest.TestCase):
    def test_valid_schema(self):
        result = parse_intent('{"action":"offer_photo","goal_change":"replace","goal":"看海边"}')
        self.assertEqual(result, TurnIntent("offer_photo", "replace", "看海边"))

    def test_invalid_responses_fail_closed(self):
        for raw in ('not json', '[]', '{}',
                    '{"action":"edit","goal_change":"keep","goal":""}',
                    '{"action":"pause","goal_change":"replace","goal":"海边"}',
                    '{"action":"continue","goal_change":"replace","goal":""}',
                    '{"action":"continue","goal_change":"keep","goal":1}'):
            with self.subTest(raw=raw), self.assertRaises(IntentError):
                parse_intent(raw)

    def test_service_receives_project_and_waiting_state(self):
        state = WorkflowState(goal="宿舍", pending_photo=True, brief=["我给你看看宿舍"],
                              last_dialogue_action="offer_photo")
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"action":"cancel_photo","goal_change":"keep","goal":""}'))])
        with patch("dialogue_intent.client") as client:
            create = client.with_options.return_value.chat.completions.create
            create.return_value = response
            self.assertEqual(interpret_turn("先不发了", state).action, "cancel_photo")
        context = json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertTrue(context["waiting_for_photo"])
        self.assertEqual(context["goal"], "宿舍")
        self.assertEqual(context["current_user_message"], "先不发了")

    def test_authentication_error_is_actionable_and_hides_provider_body(self):
        response = httpx.Response(401, request=httpx.Request("POST", "https://example.com"))
        failure = AuthenticationError("sensitive-provider-detail", response=response,
                                      body={"error": "sensitive-provider-detail"})
        with patch("dialogue_intent.client") as client:
            client.with_options.return_value.chat.completions.create.side_effect = failure
            with self.assertRaisesRegex(IntentError, "401.*DEEPSEEK_API_KEY") as caught:
                interpret_turn("晚上好", WorkflowState())
        self.assertNotIn("sensitive-provider-detail", str(caught.exception))


class IntentFlowTests(OfflineDialogueTestCase):
    def test_api_failure_is_not_reported_as_photo_upload_problem(self):
        self.intent.side_effect = IntentError("API 认证失败（401），请检查 DEEPSEEK_API_KEY。")
        state = WorkflowState()
        answer, result = reply("晚上好", state)
        self.assertIn("401", answer)
        self.assertIn("DEEPSEEK_API_KEY", answer)
        self.assertNotIn("/scene", answer)
        self.assertIs(result, state)

    def test_unspecified_switch_asks_target_not_upload(self):
        self.intent.return_value = TurnIntent("switch_goal")
        state = WorkflowState(goal="查看宿舍", pending_photo=True)
        with patch("conversation.ask_agent") as agent:
            answer, state = reply("还是换一个吧", state)
        self.assertEqual(answer, "好，想换成什么？")
        self.assertFalse(state.pending_photo)
        self.assertEqual(state.goal, "查看宿舍")
        agent.assert_not_called()

    def test_full_photo_to_planning_sequence(self):
        self.intent.side_effect = [
            TurnIntent("offer_photo", "replace", "查看宿舍"), TurnIntent("switch_goal"),
            TurnIntent("offer_photo", "replace", "查看福州照片"),
            TurnIntent("plan_shoot", "replace", "拍厦门"), TurnIntent("plan_shoot")]
        state = WorkflowState()
        with patch("conversation.ask_agent", return_value="拍摄建议") as agent:
            for text in ("我给你看看我的宿舍吧", "还是换一个吧", "换成福州的照片怎么样"):
                _, state = reply(text, state)
            agent.assert_not_called()
            answer, state = reply("算了，我又想拍厦门了", state)
            self.assertFalse(state.pending_photo)
            self.assertEqual(answer, "拍摄建议")
            self.assertNotIn("福州", agent.call_args.kwargs["context"])
            reply("给我点建议呗", state)
        self.assertEqual(agent.call_count, 2)
        self.assertIn("用户明确要求直接给建议", agent.call_args.kwargs["context"])

    def test_planning_stops_wait_even_without_goal_replacement(self):
        self.intent.return_value = TurnIntent("plan_shoot")
        state = WorkflowState(goal="拍宿舍", topic="composition", pending_photo=True,
                              brief=["想拍宿舍", "先给你看看"], paused=True)
        with patch("conversation.ask_agent", return_value="先选一角取景") as agent:
            answer, state = reply("不发了，先给我点拍摄建议", state)
        self.assertEqual(answer, "先选一角取景")
        self.assertFalse(state.pending_photo)
        self.assertFalse(state.paused)
        self.assertEqual(state.topic, "")
        self.assertIn("之前的发图等待已结束", agent.call_args.kwargs["context"])

    def test_exposure_followup_does_not_enter_planning_phase(self):
        self.intent.return_value = TurnIntent()
        state = WorkflowState(goal="拍宿舍", scene_path="dorm.jpg", topic="exposure",
                              exposure_decision={"text": "当前快门放慢一档"})
        with patch("conversation.ask_agent") as planner:
            answer, _ = reply("当前快门应该怎么设置", state)
        self.assertEqual(answer, "当前快门放慢一档")
        planner.assert_not_called()

    def test_dorm_cancel_then_seaside_does_not_give_unsolicited_tips(self):
        self.intent.side_effect = [TurnIntent("offer_photo", "replace", "拍我的宿舍"),
                                   TurnIntent("cancel_photo"),
                                   TurnIntent("offer_photo", "replace", "厦门海边")]
        with patch("conversation.ask_agent") as agent:
            hint, state = reply("我给你看看我的宿舍吧，我想拍我的宿舍", WorkflowState())
            self.assertTrue(state.pending_photo)
            cancel, state = reply("算了，不给你看我的宿舍了", state)
            self.assertFalse(state.pending_photo)
            self.assertEqual(state.goal, "拍我的宿舍")
            # 即使此前存在图片/编辑缓存，换对象也不能复用。
            state.scene_path = "dorm.jpg"
            state.last_exposure_output = "dorm_edited.jpg"
            state.exposure_decision = {"status": "hold"}
            next_hint, state = reply("我给你看看厦门的海边吧", state)
        agent.assert_not_called()
        self.assertIn("/scene", hint)
        self.assertEqual(cancel, "好，先不看照片。")
        self.assertIn("/scene", next_hint)
        self.assertTrue(state.pending_photo)
        self.assertEqual(state.goal, "厦门海边")
        self.assertFalse(state.scene_path)
        self.assertFalse(state.last_exposure_output)
        self.assertFalse(state.exposure_decision)
        self.assertNotIn("宿舍", " ".join(state.brief))

    def test_offer_unknown_object_is_not_limited_to_scene_keywords(self):
        self.intent.return_value = TurnIntent("offer_photo", "replace", "看蜥蜴")
        with patch("conversation.ask_agent") as agent:
            answer, state = reply("给你瞅瞅这只蜥蜴", WorkflowState())
        self.assertIn("/scene", answer)
        self.assertTrue(state.pending_photo)
        agent.assert_not_called()

    def test_refinement_preserves_subject_and_photo(self):
        self.intent.return_value = TurnIntent("continue", "refine", "在厦门拍梅花")
        state = WorkflowState(goal="拍梅花", brief=["拍梅花"], scene_path="flower.jpg")
        with patch("conversation.ask_agent", return_value="地点已更新"):
            _, state = reply("我在厦门", state)
        self.assertEqual(state.goal, "在厦门拍梅花")
        self.assertEqual(state.scene_path, "flower.jpg")

    def test_pause_stops_without_unrequested_advice(self):
        self.intent.return_value = TurnIntent("pause")
        with patch("conversation.ask_agent") as agent:
            _, state = reply("今天不弄了", WorkflowState(pending_photo=True))
        self.assertTrue(state.paused)
        self.assertFalse(state.pending_photo)
        agent.assert_not_called()

    def test_intent_failure_keeps_state_and_never_edits(self):
        self.intent.side_effect = IntentError("unavailable")
        state = WorkflowState(goal="宿舍", scene_path="dorm.jpg", pending_photo=True)
        before = dict(vars(state))
        with patch("conversation.correct_exposure_photo") as edit, patch("conversation.ask_agent") as agent:
            answer, after = reply("不用帮我矫正曝光", state)
        self.assertIn("重试", answer)
        self.assertEqual(vars(after), before)
        edit.assert_not_called()
        agent.assert_not_called()

    def test_explicit_commands_bypass_semantic_api(self):
        self.intent.side_effect = AssertionError("commands must not call intent service")
        answer, _ = reply("/scene Z:/missing/photo.jpg", WorkflowState())
        self.assertIn("找不到照片", answer)
        self.intent.assert_not_called()

    def test_waiting_survives_failed_photo_path(self):
        state = WorkflowState(goal="看宿舍", pending_photo=True)
        _, state = reply("/scene Z:/missing/photo.jpg", state)
        self.assertTrue(state.pending_photo)

    def test_repeated_turns_do_not_force_advice_mode(self):
        state = WorkflowState(goal="拍宿舍", brief=["拍宿舍", "家里"])
        with patch("conversation.ask_agent", return_value="好的") as agent:
            reply("嗯", state)
        self.assertNotIn("用户明确要求直接给建议", agent.call_args.kwargs["context"])
