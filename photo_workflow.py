"""把拍摄策划、现场曝光判断和成片修图串成分阶段工作流。"""

from dataclasses import dataclass
from pathlib import Path
import re

from agents import ask_agent
from exposure_engine import VISION_INSTRUCTIONS, assess_z30_jpeg, parse_observation
from exposure_curve import apply_exposure_curve, build_exposure_curve
from exposure_curve.engine import code_ev_error
from histogram import (analyze_histogram, luminance_at_percentile,
                       measure_subject, summarize_histogram)
from image_input import image_info
from image_input.vision import describe_image
from orchestrator import plan_project, needs_brief
from photo_editing import apply_edit
from photo_editing.planner import suggest_recipe
from preset_library import apply_preset, load_preset, resolve_preset


@dataclass
class WorkflowState:
    goal: str = ""
    plan: str = ""
    exposure: str = ""
    plan_ready: bool = True
    intake_prompt: str = ""
    brief: list[str] | None = None
    scene_path: str = ""
    scene_signature: tuple[int, int] | None = None
    scene_observation: str = ""
    scene_histogram: str = ""
    scene_exif: dict | None = None
    exposure_decision: dict | None = None
    last_exposure_output: str = ""
    last_exposure_signature: tuple[int, int] | None = None
    last_exposure_observation: str = ""
    topic: str = ""
    paused: bool = False
    pending_photo: bool = False
    last_dialogue_action: str = ""

    def __post_init__(self):
        if self.brief is None:
            self.brief = [self.goal] if self.goal else []


class SceneMismatch(ValueError):
    """照片场景与当前项目明显不同，禁止把旧项目交给下游专家。"""


def _photo_signature(path: str | Path) -> tuple[int, int]:
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _exposure_evidence(path: str | Path, observation: str,
                       retry_bad_sample: bool = False) -> tuple[str, dict, dict]:
    """用像素核对视觉采样；落在背景时最多重新定位一次。"""
    labels = parse_observation(observation)
    metrics = analyze_histogram(path, labels["regions"])
    if not retry_bad_sample or labels["subject_exposure"] == "不确定":
        return observation, labels, metrics
    if measure_subject(metrics, labels):
        return observation, labels, metrics
    region = (metrics["regions"].get("subject_sample") or
              metrics["regions"].get("subject"))
    if not region:
        return observation, labels, metrics
    sample = region["luminance_percentiles"]
    feedback = (f"\n上一次主体采样区实测 P50={sample['p50']:.0f}、"
                f"P99={sample['p99']:.0f}、近黑 {region['near_black_percent']:.1f}%，"
                "无法可靠代表主体，可能选中了背景或空隙。"
                "请重新把主体采样区紧贴你描述的可见主体表面中清晰、有代表性的一小块，"
                "避开背景、枝条和点状光源；不要重复原坐标。"
                "月亮、灯泡等点状光源不能标成纹理高光。"
                f"\n上次观察：{observation[:600]}")
    retried = describe_image(str(path), VISION_INSTRUCTIONS + feedback)
    retry_labels = parse_observation(retried)
    retry_metrics = analyze_histogram(path, retry_labels["regions"])
    if measure_subject(retry_metrics, retry_labels):
        return retried, retry_labels, retry_metrics
    return observation, labels, metrics


def _scene_type(observation: str) -> str:
    """视觉模型按约定在首行标明场景；不确定时不强判。"""
    first_line = observation.splitlines()[0] if observation else ""
    if re.search(r"场景类型\s*[：:]\s*室内", first_line):
        return "indoor"
    if re.search(r"场景类型\s*[：:]\s*室外", first_line):
        return "outdoor"
    if re.search(r"(?:这张|画面|场景).{0,12}室内|室内(?:照片|场景|空间)", first_line):
        return "indoor"
    if re.search(r"(?:这张|画面|场景).{0,12}(?:室外|户外|海边|沙滩)", first_line):
        return "outdoor"
    return "unknown"


def _expected_scene(goal: str) -> str:
    if "室内" in goal or "房间" in goal:
        return "indoor"
    if "室外" in goal or "户外" in goal or "海边" in goal or "沙滩" in goal:
        return "outdoor"
    return "unknown"


def start_project(goal: str, history: list | None = None) -> WorkflowState:
    """只输出整体拍摄方案；等待用户提供现场照片。"""
    if needs_brief(goal):
        return WorkflowState(goal=goal, plan_ready=False,
                             intake_prompt=plan_project(goal, history or []))
    return WorkflowState(goal=goal, plan=plan_project(goal, history or []),
                         plan_ready=True)


def analyze_scene(path: str, state: WorkflowState, focus: str = "exposure") -> str:
    """读取场景证据；曝光数值由 Z30 JPEG 规则引擎计算。"""
    if not state.goal:
        raise ValueError("请先描述想拍什么，再提供现场照片。")
    project_goal = "\n".join(state.brief[-6:]) if state.brief else state.goal
    info = image_info(path)
    observation = describe_image(path, VISION_INSTRUCTIONS)
    actual, expected = _scene_type(observation), _expected_scene(state.goal)
    if actual != "unknown" and expected != "unknown" and actual != expected:
        actual_label = "室内" if actual == "indoor" else "室外"
        expected_label = "室内" if expected == "indoor" else "室外"
        raise SceneMismatch(
            f"这张看起来是{actual_label}照片，但当前项目是{expected_label}拍摄。"
            f"我先不套用旧方案。想切换项目就直接说‘我现在想拍{actual_label}照’，"
            "否则请用 `/scene 照片路径` 给我当前项目的现场照。")
    if focus != "composition":
        observation, labels, metrics = _exposure_evidence(path, observation, True)
    state.scene_observation = observation
    state.scene_signature = _photo_signature(path)
    state.scene_exif = info["exif"]
    # 新照片是新的曝光证据，不能沿用上一张的快门建议。
    state.exposure = ""
    state.exposure_decision = None
    if not state.plan_ready:
        state.plan = ask_agent(
            "shooting_plan_design", project_goal,
            context=(f"用户已提供现场/试拍图。可见情况：{observation}\n"
                     f"照片信息：{info}\n只给简洁的整体拍摄方案，避免无关分镜和长篇清单。"),
            max_tokens=350, use_kb=False,
        )
        state.plan_ready = True
    if focus == "composition":
        return observation
    state.scene_histogram = summarize_histogram(metrics)
    decision = assess_z30_jpeg(info, metrics, observation)
    state.exposure_decision = decision
    state.exposure = decision["text"]
    return state.exposure


def assess_current_scene_exposure(state: WorkflowState) -> str:
    """已有同一张照片的视觉标注时复用它，只重新计算真实像素与 EXIF。"""
    if not state.scene_path:
        raise ValueError("尚未提供照片；请先用 /scene 照片完整路径。")
    source = Path(state.scene_path).expanduser().resolve()
    if (not state.scene_observation or
            (state.scene_signature is not None and
             state.scene_signature != _photo_signature(source))):
        return analyze_scene(str(source), state)
    info = image_info(source)
    labels = parse_observation(state.scene_observation)
    metrics = analyze_histogram(source, labels["regions"])
    decision = assess_z30_jpeg(info, metrics, state.scene_observation)
    state.scene_exif = info["exif"]
    state.scene_histogram = summarize_histogram(metrics)
    state.exposure_decision = decision
    state.exposure = decision["text"]
    return state.exposure


def correct_exposure_photo(path: str, state: WorkflowState,
                           output: str | None = None,
                           adjustment_ev: float | None = None) -> tuple[Path, str]:
    """曝光助手看图后自动生成曲线，另存照片，并核验主体剩余 EV 偏差。"""
    source = Path(path).expanduser().resolve()
    info = image_info(source)
    model = (info.get("exif") or {}).get("Model", "")
    if info.get("format") not in {"JPEG", "MPO"} or not re.search(r"\bZ\s*30\b", model, re.I):
        raise ValueError("自动曝光曲线需要带尼康 Z30 机型信息的 JPEG 或其修正版（含 MPO 主画面）。")
    signature = _photo_signature(source)
    cached = (state.scene_path == str(source) and state.scene_observation and
              (state.scene_signature is None or state.scene_signature == signature))
    cached_output = (state.last_exposure_output == str(source) and
                     state.last_exposure_observation and
                     state.last_exposure_signature == signature)
    observation = (state.scene_observation if cached else
                   state.last_exposure_observation if cached_output else
                   describe_image(source, VISION_INSTRUCTIONS))
    actual, expected = _scene_type(observation), _expected_scene(state.goal)
    if actual != "unknown" and expected != "unknown" and actual != expected:
        raise SceneMismatch("这张照片与当前拍摄项目不符，请先切换项目或换照片。")
    observation, labels, before = _exposure_evidence(source, observation, not (cached or cached_output))
    if not ({"subject", "subject_sample"} & labels["regions"].keys()):
        raise ValueError("未能从画面中可靠定位主体；请先用 /scene 检查照片或明确指出主体。")
    plan = build_exposure_curve(before, labels, adjustment_ev=adjustment_ev)
    result = apply_exposure_curve(source, plan, output)
    after = analyze_histogram(result.output, labels["regions"])
    actual_code = luminance_at_percentile(
        after["regions"][plan.subject_region_name], plan.subject_percentile)
    remaining_ev = code_ev_error(actual_code, plan.target_code)
    near_white_before = before["near_white_percent"]
    near_white_after = after["near_white_percent"]
    reached = abs(remaining_ev) <= 1.0
    status = "距程序建议目标在 ±1 EV 内" if reached else "距程序建议目标仍超出 ±1 EV"
    highlight_before = (None if labels["highlight_kind"] == "点光源" else
                        before.get("regions", {}).get("highlight"))
    highlight_after = (None if labels["highlight_kind"] == "点光源" else
                       after.get("regions", {}).get("highlight"))
    highlight_clipped = (highlight_before and highlight_after and
                         highlight_after["near_white_percent"] >
                         highlight_before["near_white_percent"] + 1)
    warnings = []
    if near_white_after > near_white_before + 1 or highlight_clipped:
        warnings.append("近白面积增加，请检查重要高光")
    if abs(plan.requested_ev) > 2:
        warnings.append("原片偏差较大，暗部噪声或断层可能被放大")
    warning = "；" + "；".join(warnings) if warnings else ""
    notes = (f"已由曝光助手生成并应用单调明暗曲线，另存曲线数据：{result.curve_file}。"
             f"主体采样 P{plan.subject_percentile:.0f} {plan.source_code:.0f}→{actual_code:.0f}，"
             f"估计目标 {plan.target_code:.0f}；"
             f"修后相对目标偏差 {remaining_ev:+.2f} EV，{status}{warning}。"
             "该目标是程序建议，不代表你期望的最终亮度；可继续说‘再调亮一点’。"
             "这是 JPEG 亮度估计，已丢失的细节无法恢复。")
    if adjustment_ev is not None:
        notes = (f"已按你的要求{'提亮' if adjustment_ev > 0 else '压暗'}，"
                 f"目标约 {adjustment_ev:+.1f} EV；主体采样 "
                 f"P{plan.subject_percentile:.0f} {plan.source_code:.0f}→{actual_code:.0f}。"
                 f"曲线数据：{result.curve_file}{warning}。")
    if state.scene_path != str(source):
        state.exposure_decision = None
        state.exposure = ""
    state.scene_path = str(source)
    state.scene_signature = signature
    state.scene_observation = observation
    state.scene_exif = info["exif"]
    state.scene_histogram = summarize_histogram(before)
    state.topic = "exposure"
    state.last_exposure_output = str(result.output)
    state.last_exposure_signature = _photo_signature(result.output)
    state.last_exposure_observation = observation
    return result.output, notes


def describe_exposure_curve(path: str, state: WorkflowState) -> str:
    """分析当前照片应如何拉曝光曲线；只读，不生成修图文件。"""
    source = Path(path).expanduser().resolve()
    info = image_info(source)
    if info.get("format") not in {"JPEG", "MPO"}:
        return "当前不是 JPEG，无法用 Z30 JPEG 曝光曲线流程分析。"
    model = (info.get("exif") or {}).get("Model", "")
    if not re.search(r"\bZ\s*30\b", model, re.I):
        return "这张照片的 EXIF 未确认是尼康 Z30 拍摄的 JPEG；Z30 曝光曲线流程不适用，不能据此提示 /exposure-edit。"
    signature = _photo_signature(source)
    cached = (state.scene_path == str(source) and state.scene_observation and
              (state.scene_signature is None or state.scene_signature == signature))
    observation = (state.scene_observation if cached else
                   describe_image(source, VISION_INSTRUCTIONS))
    observation, labels, metrics = _exposure_evidence(source, observation, not cached)
    overall = metrics["luminance_percentiles"]
    prefix = (f"当前照片亮度 P01/P50/P99={overall['p01']:.0f}/"
              f"{overall['p50']:.0f}/{overall['p99']:.0f}。")
    subject = measure_subject(metrics, labels)
    if not subject or labels["subject_exposure"] == "不确定":
        return prefix + "主体区域或其曝光判断不可靠，不能仅凭全图直方图给出拉曲线方向。"
    subject_code = subject["code"]
    sample_label = f"主体采样 P{subject['percentile']:.0f}={subject_code:.0f}"
    if labels["subject_exposure"] == "合适":
        return (prefix + f"{sample_label}，当前判断为曝光可用。"
                "自动方案建议保持接近对角线；这并非必须保持的亮度，"
                "你仍可说‘再调亮一点’继续调整。"
                "此处只分析曲线，没有生成或修改照片。")
    try:
        plan = build_exposure_curve(metrics, labels)
    except ValueError as exc:
        return prefix + str(exc)
    points = " → ".join(f"({x:.0f},{y:.0f})" for x, y in plan.points)
    direction = "抬暗部和中间调" if plan.state == "偏暗" else "压低主体中间调"
    return (prefix + f"{sample_label}，建议{direction}、保护亮部。"
            f"拟用曲线控制点：{points}；估计目标采样亮度={plan.target_code:.0f}。"
            "这是拟议曲线，尚未改照片；输入 /exposure-edit 可实际应用并核验。")


def edit_finished_photo(path: str, state: WorkflowState,
                        output: str | None = None,
                        preset_name: str | None = None,
                        goal_override: str | None = None) -> tuple[Path, str]:
    """先另存处理，再核对输出像素，最后生成如实说明。"""
    if not state.goal:
        raise ValueError("请先描述拍摄目标，再处理成片。")
    if preset_name:
        entry = resolve_preset(preset_name)
        preset = load_preset(entry)
        before = analyze_histogram(path)
        result = apply_preset(path, preset, output)
        after = analyze_histogram(result.output)
        before_p50 = before["luminance_percentiles"]["p50"]
        after_p50 = after["luminance_percentiles"]["p50"]
        applied = "、".join(result.applied)
        omitted = "、".join(result.not_reproduced) if result.not_reproduced else "无明确未执行项"
        notes = (f"已近似应用预设“{result.preset_id}”：{applied}。"
                 f"实测 P50 {before_p50:.0f}→{after_p50:.0f}，"
                 f"近白 {before['near_white_percent']:.2f}%→{after['near_white_percent']:.2f}%。"
                 f"未等价复现：{omitted}。这不是 Adobe 原生渲染，请对照预览检查肤色和高光。")
        return result.output, notes
    project_goal = goal_override or ("\n".join(state.brief[-6:]) if state.brief else state.goal)
    recipe, observation = suggest_recipe(path, project_goal)
    before = analyze_histogram(path)
    result = apply_edit(path, recipe, output)
    after = analyze_histogram(result)
    b, a = before["luminance_percentiles"], after["luminance_percentiles"]
    measured = (f"已执行全局调整：曝光 {recipe.exposure_ev:+g} EV、"
                f"对比 {recipe.contrast:g}、饱和 {recipe.saturation:g}、"
                f"冷暖 {recipe.warmth:+g}。"
                f"修前→修后 P50 {b['p50']:.0f}→{a['p50']:.0f}，"
                f"近白 {before['near_white_percent']:.2f}%→{after['near_white_percent']:.2f}%，"
                f"近黑 {before['near_black_percent']:.2f}%→{after['near_black_percent']:.2f}%。")
    warnings = []
    if after["near_white_percent"] > before["near_white_percent"] + 1:
        warnings.append("近白区域明显增加，请检查高光细节")
    if after["near_black_percent"] > before["near_black_percent"] + 1:
        warnings.append("近黑区域明显增加，请检查暗部细节")
    warning = f"提醒：{'；'.join(warnings)}。" if warnings else ""
    try:
        notes = ask_agent(
            "post_processing_guide", project_goal,
            context=(f"策划方案：{state.plan}\n曝光判断：{state.exposure}\n"
                     f"原片：{Path(path).name}\n视觉观察：{observation}\n"
                     f"原片直方图：{summarize_histogram(before)}\n"
                     f"输出文件：{result.name}\n输出直方图：{summarize_histogram(after)}\n"
                     f"实际执行与修后核验：{measured}{warning}"
                     "文件已生成。只补充一句确有画面依据、且尚未执行的局部处理建议；"
                     "没有明确局部问题就说暂无明确的局部精修需求。"
                     "不要重复已执行参数、直方图数字，也不要假设不存在的主体。"),
            max_tokens=100, use_kb=False,
        )
        if re.search(r"(?:请|先).{0,60}(?:发|传|上传|提供).{0,60}(?:原片|照片|图片|图)|"
                     r"(?:请|先).{0,60}(?:原片|照片|图片|图).{0,15}(?:发|传|上传|提供)|"
                     r"(?:还没|没有|未).{0,8}(?:看到|收到).{0,8}(?:原片|照片|图片)", notes):
            notes = "原片已读取，文件已生成；暂无可靠的局部精修建议。"
    except Exception as exc:
        notes = f"后期文字建议未生成（{type(exc).__name__}）；文件仍已保存。"
    return result, f"{measured}{warning}\n{notes}"
