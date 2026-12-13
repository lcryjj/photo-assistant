"""显式运行才调用配置的文本 API；不上传照片、不打印密钥。"""
import json
from unittest.mock import patch

from conversation import reply
from dialogue_intent import IntentError, interpret_turn
from photo_workflow import WorkflowState


def main():
    results = []
    state = WorkflowState()
    for text, waiting, expected in [
        ("我给你看看我的宿舍吧，我想拍我的宿舍", True, "/scene"),
        ("算了，不给你看我的宿舍了", False, "先不看照片"),
        ("我给你看看厦门的海边吧", True, "/scene"),
    ]:
        with patch("conversation.ask_agent", side_effect=AssertionError("不应调用专家给建议")):
            answer, state = reply(text, state)
        passed = expected in answer and state.pending_photo == waiting
        if "厦门" in text:
            passed = passed and "宿舍" not in state.goal and "海边" in state.goal
        item = {"text": text, "answer": answer, "goal": state.goal, "passed": passed}
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    cases = [
        ("让你瞧瞧我刚拍的那只蜥蜴", "offer_photo", "replace"),
        ("发张咖啡拉花给你瞅瞅", "offer_photo", "replace"),
        ("先不传了", "cancel_photo", "keep"),
        ("不用看刚才那个了", "cancel_photo", "keep"),
        ("不看宿舍了，给你看厦门的海边", "offer_photo", "replace"),
        ("不给你看照片了，直接告诉我怎么拍海浪", "plan_shoot", "replace"),
        ("这张照片的曝光正常吗", "continue", "keep"),
        ("你能直接帮我矫正曝光吗", "continue", "keep"),
        ("不够亮啊，能不能再调亮一点", "continue", "keep"),
        ("给我点这张照片的曝光建议", "continue", "keep"),
        ("我不想直接调整曝光补偿，有没有调节快门的方法", "continue", "keep"),
    ]
    for text, action, change in cases:
        state = WorkflowState(goal="拍宿舍", pending_photo=True, scene_path="dorm.jpg",
                              brief=["拍宿舍", "我给你看看"], last_exposure_output="edited.jpg")
        intent = interpret_turn(text, state)
        item = {"text": text, "intent": vars(intent),
                "passed": intent.action == action and intent.goal_change == change}
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    # 每一步携带前一步的真实状态，测试展示 -> 换目标 -> 拍摄策划，不能用孤立单句代替。
    sequences = [
        [("我给你看看我的宿舍吧", "offer_photo", True, False),
         ("还是换一个吧", "switch_goal", False, False),
         ("换成福州的照片怎么样", "offer_photo", True, False),
         ("算了，我又想拍厦门了", "plan_shoot", False, True),
         # 已进入策划后，“继续”和“策划”都是有效标签；关键是不再等待发图且调用策划。
         ("给我点建议呗", ("plan_shoot", "continue"), False, True)],
        [("给你瞅瞅我的盆栽", "offer_photo", True, False),
         ("换个别的吧", "switch_goal", False, False),
         ("改看我家的猫如何", "offer_photo", True, False),
         ("不看了，明天准备去拍山景", "plan_shoot", False, True)],
    ]
    for sequence in sequences:
        state = WorkflowState()
        for text, action, waiting, calls_planner in sequence:
            with patch("conversation.ask_agent", return_value="拍摄策划测试响应") as planner:
                answer, state = reply(text, state)
            allowed_actions = action if isinstance(action, tuple) else (action,)
            item = {"text": text, "answer": answer, "action": state.last_dialogue_action,
                    "goal": state.goal, "passed": state.last_dialogue_action in allowed_actions
                    and state.pending_photo == waiting and bool(planner.call_count) == calls_planner}
            results.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
    print(f"Passed {sum(item['passed'] for item in results)}/{len(results)}", flush=True)
    if not all(item["passed"] for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except IntentError:
        raise SystemExit("API 意图测试未完成：连接失败或响应无效；请检查服务配置后重试。") from None
