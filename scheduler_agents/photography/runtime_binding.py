"""Three photography actions exposed to the scheduler's isolated worker.

These actions provide planning, exposure advice, and post-processing advice.
The offline mode exists for integration tests and never calls a model or edits
a photograph.
"""

import json
import re
import sys
from pathlib import Path

from schemas import ExecutionResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _photo_path(task: str, history: list | None = None) -> Path | None:
    """Find an existing path in the task or a follow-up answer."""
    texts = [str(item.get("content", "")) for item in (history or []) if item.get("role") == "user"]
    texts.reverse()
    texts.append(task)
    for text in texts:
        for match in re.finditer(r'(?:[A-Za-z]:[\\/]|/)[^\r\n"<>|?*]+?\.(?:jpe?g|png|webp|mpo)', text, re.I):
            candidate = Path(match.group(0).strip())
            if candidate.is_file():
                return candidate.resolve()
    return None


def _result(request, status: str, answer: str, data: dict | None = None) -> ExecutionResult:
    mapped = {"success": "success", "needs_input": "missing_info", "failure": "failure"}[status]
    return ExecutionResult(request_id=request.request_id, status=mapped,
                           success=status == "success", message=answer,
                           output=({"status": "success", "answer": answer, "data": data or {}}
                                   if status == "success" else {}))


class _PhotoBinding:
    supported_actions = ("run",)

    def __init__(self, offline: bool = False):
        self.offline = offline
        self.configured = True

    def execute(self, request, state=None):
        if request.action != "run":
            return _result(request, "failure", "只支持 run 动作")
        task = request.parameters["task"]
        context = request.context or {}
        try:
            return self.run(request, task, context)
        except Exception as exc:
            return _result(request, "failure", f"摄影能力执行失败：{type(exc).__name__}: {exc}")


class ShootingPlanBinding(_PhotoBinding):
    agent_id = "shooting_plan_design"

    def run(self, request, task, context):
        if self.offline:
            answer = f"离线联调方案：{task}"
        else:
            from agents import ask_agent
            upstream = request.parameters.get("context", {}).get("upstream", {})
            history = context.get("history", [])
            answer = ask_agent(self.agent_id, task, history=history,
                               context=json.dumps(upstream, ensure_ascii=False) if upstream else None,
                               use_kb=False)
        return _result(request, "success", answer, {"shooting_plan": answer})


class ExposureBinding(_PhotoBinding):
    agent_id = "exposure_control"

    def run(self, request, task, context):
        photo = _photo_path(task, context.get("history"))
        if photo is None:
            return _result(request, "needs_input", "请提供一张尼康 Z30 现场 JPEG 的完整路径。")
        if self.offline:
            from image_input import image_info, capture_parameters
            info = image_info(photo)
            answer = f"离线联调已读取 {photo.name}；{capture_parameters(info['exif'])}。"
        else:
            from photo_workflow import WorkflowState, analyze_scene
            state = WorkflowState(goal="分析这张照片的现场曝光", plan_ready=True)
            answer = analyze_scene(str(photo), state)
            decision_status = (state.exposure_decision or {}).get("status")
            if decision_status in {"unsupported", "edited", "missing_exif"}:
                return _result(request, "failure", answer)
            if decision_status == "uncertain":
                return _result(request, "needs_input", answer)
        return _result(request, "success", answer,
                       {"exposure_assessment": answer, "photo_path": str(photo)})


class PostProcessingBinding(_PhotoBinding):
    agent_id = "post_processing_guide"

    def run(self, request, task, context):
        photo = _photo_path(task, context.get("history"))
        if photo is None:
            return _result(request, "needs_input", "请提供要评价或处理的照片完整路径。")
        upstream = request.parameters.get("context", {}).get("upstream", {})
        if self.offline:
            answer = f"离线联调已收到 {photo.name}；上游信息：{', '.join(upstream)}。"
        else:
            from agents import ask_agent
            from image_input.vision import describe_image
            observation = describe_image(
                str(photo), "简述照片可见主体、光线和一两个有依据的后期改进点；不猜测看不到的内容。")
            answer = ask_agent(self.agent_id, task,
                               context=(f"原片 {photo} 已由图像模块读取，绝对不要要求用户再次提供。"
                                        f"\n基于原片像素的视觉观察：{observation}"
                                        f"\n上游：{json.dumps(upstream, ensure_ascii=False)}"
                                        "\n现在直接回答这张照片可以如何调整；尚未实际修改文件。"),
                               use_kb=False)
            if re.search(r"(?:请|先).{0,20}(?:发|传|上传|提供).{0,20}(?:原片|照片|图片)|"
                         r"(?:没有|未).{0,8}(?:看到|收到).{0,8}(?:照片|图片|原片)", answer):
                # The observed pixels are already available; do not falsely claim
                # the user must send the same image again.
                answer = f"已查看 {photo.name}。{observation}"
        return _result(request, "success", answer, {"post_processing": answer})
