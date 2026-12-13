"""Z30 JPEG 现场重拍建议：视觉只标注区域，数值由像素和 EXIF 计算。"""

from __future__ import annotations

import math
import re

from exposure_math import exif_number


VISION_INSTRUCTIONS = (
    "首行必须写‘场景类型：室内’、‘场景类型：室外’或‘场景类型：不确定’。"
    "简要描述可见主体、光线、构图引导线、遮挡和倾斜。再逐行输出以下字段，勿省略：\n"
    "画面基调：高调/低调/常规/不确定（灰白明亮场景是高调，不等于过曝）\n"
    "主体曝光：偏暗/合适/偏亮/不确定（以主体应有质感判断，不凭全图平均亮度）\n"
    "重要高光：有纹理/接近纯白/纯白/无/不确定（只指应保留细节的区域；灯泡等点光可忽略）\n"
    "主体区域：x1,y1,x2,y2 或 无\n"
    "主体采样区：x1,y1,x2,y2 或 无（在主体区域内挑一小块有代表性的主体表面，"
    "尽量只包含花瓣/脸/物体，避开黑背景；主体零散时尤其要给出，不能把整片背景当主体）\n"
    "主体相对背景：更亮/更暗/相近/不确定（只比较主体表面与采样框内的周围背景）\n"
    "高光区域：x1,y1,x2,y2 或 无\n"
    "高光区域性质：纹理高光/点光源/无/不确定（月亮、灯泡、强镜面点反射属于点光源；"
    "即使纯白也不应阻止主体向右曝光。若另有需保纹理的花瓣或皮肤亮部，应把高光区域标在后者）\n"
    "坐标相对最终显示方向的整张图，左上(0,0)、右下(1000,1000)。"
    "仅在能看清区域时给矩形；不要虚构 EXIF、照度或 EV。"
)

_SHUTTER_DENOMINATORS = (4000, 3200, 2500, 2000, 1600, 1250, 1000,
                         800, 640, 500, 400, 320, 250, 200, 160, 125,
                         100, 80, 60, 50, 40, 30, 25, 20, 15, 13, 10,
                         8, 6, 5, 4, 3, 2)
_SHUTTER_SECONDS = sorted([1 / x for x in _SHUTTER_DENOMINATORS] +
                          [1, 1.3, 1.6, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 15, 20, 25, 30])


def parse_observation(observation: str) -> dict:
    """视觉模型只能提供语义标签/候选区域；非法坐标不参与数值判断。"""
    def field(name: str, options: tuple[str, ...]) -> str:
        match = re.search(rf"^{name}\s*[：:]\s*([^\r\n]+)", observation, re.M)
        if not match:
            return "不确定"
        value = match.group(1).strip()
        return value if value in options else "不确定"

    regions = {}
    for name, label in (("subject", "主体区域"), ("subject_sample", "主体采样区"),
                        ("highlight", "高光区域")):
        match = re.search(rf"^{label}\s*[：:]\s*(\d+)\s*[,，]\s*(\d+)\s*[,，]\s*"
                          rf"(\d+)\s*[,，]\s*(\d+)\s*$", observation, re.M)
        if match:
            box = tuple(map(int, match.groups()))
            if (0 <= box[0] < box[2] <= 1000 and
                    0 <= box[1] < box[3] <= 1000 and
                    (box[2] - box[0]) * (box[3] - box[1]) >= 400):
                regions[name] = box
    if "subject_sample" in regions and "subject" in regions:
        sample, subject = regions["subject_sample"], regions["subject"]
        if not (subject[0] <= sample[0] < sample[2] <= subject[2] and
                subject[1] <= sample[1] < sample[3] <= subject[3]):
            del regions["subject_sample"]
    return {
        "tone": field("画面基调", ("高调", "低调", "常规", "不确定")),
        "subject_exposure": field("主体曝光", ("偏暗", "合适", "偏亮", "不确定")),
        "subject_relation": field("主体相对背景", ("更亮", "更暗", "相近", "不确定")),
        "highlight": field("重要高光", ("有纹理", "接近纯白", "纯白", "无", "不确定")),
        "highlight_kind": field("高光区域性质", ("纹理高光", "点光源", "无", "不确定")),
        "regions": regions,
    }


def _linear(code: float) -> float:
    value = max(0.0, min(1.0, code / 255))
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _third_stop(value: float) -> float:
    return round(max(-2.0, min(2.0, value)) * 3) / 3


def _shutter_label(seconds: float) -> str:
    nearest = min(_SHUTTER_SECONDS, key=lambda item: abs(math.log2(item / seconds)))
    if nearest < 1:
        return f"1/{round(1 / nearest)} 秒"
    return f"{nearest:g} 秒"


def _lens_max_aperture(exif: dict, focal: float) -> float | None:
    """只在 EXIF 能确定当前焦距的最大光圈时返回数值。"""
    numbers = re.findall(r"\d+(?:\.\d+)?", str(exif.get("LensSpecification", "")))
    if len(numbers) < 4:
        return None
    wide, tele, wide_aperture, tele_aperture = map(float, numbers[:4])
    if not (0 < wide <= tele and 0 < wide_aperture <= tele_aperture):
        return None
    if abs(wide_aperture - tele_aperture) < 0.05:
        return wide_aperture
    if abs(focal - wide) < 0.2:
        return wide_aperture
    if abs(focal - tele) < 0.2:
        return tele_aperture
    # 变焦镜头的中间焦距不能从两个端点推断最大光圈。
    return None


def _camera_setting(exif: dict, ev: float) -> str:
    seconds = exif_number(exif["ExposureTime"])
    aperture = exif_number(exif["FNumber"])
    iso = exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity")
    target = seconds * 2 ** ev
    shutter_valid = 1 / 4000 <= target <= 30
    shutter = _shutter_label(target) if shutter_valid else "超出 1/4000–30 秒范围"
    try:
        focal = exif_number(exif.get("FocalLength", "0"))
    except (ValueError, ZeroDivisionError):
        focal = 0
    safe_seconds = 1 / max(60, 1.5 * focal) if focal > 0 else 1 / 60
    handheld_risk = ev > 0 and target > safe_seconds
    alternate = ""
    if handheld_risk:
        aperture_values = (1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 2.8, 3.2, 3.5,
                           4, 4.5, 5, 5.6, 6.3, 7.1, 8, 9, 10, 11, 13, 16, 22)
        iso_values = (100, 125, 160, 200, 250, 320, 400, 500, 640, 800,
                      1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000,
                      6400, 8000, 10000, 12800, 16000, 20000, 25600, 51200)
        aperture_target = aperture / 2 ** (ev / 2)
        iso_target = float(iso) * 2 ** ev
        iso_setting = min(iso_values,
                          key=lambda value: abs(math.log2(value / iso_target)))
        lens_name = str(exif.get("LensModel", "")).strip("\x00 ")
        lens_prefix = f"当前镜头 {lens_name}：" if lens_name else "当前镜头："
        max_aperture = _lens_max_aperture(exif, focal)
        if max_aperture is None:
            aperture_option = (f"{lens_prefix}无法从 EXIF 确认 {focal:g} mm 的最大光圈，"
                               "不报具体更大光圈；")
        elif max_aperture >= aperture - 0.05:
            aperture_option = f"{lens_prefix}在 {focal:g} mm 已接近最大 f/{max_aperture:g}；"
        else:
            available = [value for value in (*aperture_values, max_aperture, aperture) if
                         max_aperture - 0.05 <= value <= aperture + 0.05]
            aperture_setting = min(available,
                                   key=lambda value: abs(math.log2(value / aperture_target)))
            gained_ev = 2 * math.log2(aperture / aperture_setting)
            remaining_iso = float(iso) * 2 ** max(0, ev - gained_ev)
            combined_iso = min(iso_values,
                               key=lambda value: abs(math.log2(value / remaining_iso)))
            aperture_option = (f"{lens_prefix}在 {focal:g} mm 最大 f/{max_aperture:g}，"
                               f"光圈开到 f/{aperture_setting:g}，"
                               f"ISO 约 {combined_iso}；")
        iso_option = (f"如需保景深则 ISO 约 {iso_setting}（噪点会增加）。"
                      if iso_target <= 51200 else
                      "若需保景深，所需 ISO 超出常用范围，应补光或改变拍摄条件。")
        slow_shutter_note = ("若主体静止，可开启镜头 VR、支稳相机试较慢快门并放大检查；"
                             "有三脚架更稳。" if re.search(r"\bVR\b", lens_name, re.I) else
                             "只有三脚架且主体不动时才考虑放慢快门。")
        alternate = (f"仅改快门会到 {shutter}，慢于该焦距约 {_shutter_label(safe_seconds)}"
                     f"的保守手持起点，不宜直接手持；建议保持本张 {_shutter_label(seconds)}，"
                     f"{aperture_option}{iso_option}"
                     f"{slow_shutter_note}")
    mode = str(exif.get("ExposureProgram", ""))
    if mode in ("2", "3", "4"):
        try:
            current_comp = exif_number(exif.get("ExposureBiasValue", "0"))
        except (ValueError, ZeroDivisionError):
            current_comp = 0.0
        label = {"2": "P", "3": "A", "4": "S"}[mode]
        manual = (f"若改用 M 档并固定 f/{aperture:g}、ISO {iso}，快门约 {shutter}。"
                  if shutter_valid else "该调整无法仅靠 M 档快门完成。")
        return (f"{label} 档把曝光补偿从 {current_comp:+.1f} 调到 "
                f"{current_comp + ev:+.1f} EV，下一张核对实际快门/光圈/ISO。"
                f"{manual}{alternate}")
    if not shutter_valid:
        return (f"目标快门{shutter}；不能仅靠快门完成，"
                "需另定光圈/ISO 或改变拍摄条件。")
    if handheld_risk:
        return (f"M 档关闭自动 ISO：{alternate}"
                "若保留自动 ISO，需核对下一张的实际 ISO，避免调整被抵消。")
    return (f"若用 M 档并关闭自动 ISO，保持 f/{aperture:g}、ISO {iso}，"
            f"快门调到约 {shutter}。若开启自动 ISO，先关闭或核对下一张 ISO，"
            "否则快门变化可能被自动 ISO 抵消。")


def assess_z30_jpeg(info: dict, metrics: dict, observation: str) -> dict:
    result = _assess_z30_jpeg(info, metrics, observation)
    if result["status"] in {"increase", "decrease", "hold", "tradeoff"}:
        result["text"] += "此建议按未编辑试拍估算；仅凭 EXIF 无法确认是否直出。"
    return result


def _assess_z30_jpeg(info: dict, metrics: dict, observation: str) -> dict:
    """给出保守的下一张参数；这是 JPEG 试拍估计，不是 RAW 传感器测光。"""
    exif = info.get("exif") or {}
    if info.get("format") not in {"JPEG", "MPO"} or not re.search(r"\bZ\s*30\b", exif.get("Model", ""), re.I):
        return {"status": "unsupported", "ev": None,
                "text": "曝光重拍只接受尼康 Z30 直出 JPEG（含 JPG 内的 MPO 主画面）；这张的格式或机型 EXIF 不符合要求。"}
    if info.get("provenance", {}).get("status") == "edited":
        return {"status": "edited", "ev": None,
                "text": "这张照片有编辑记录，保留的 EXIF 只说明原始拍摄设置。"
                        "不能将修后亮度与这些设置对应来推算重拍参数。"
                        "可以继续分析或调整这张图；想更亮可直接说‘再调亮一点’。"
                        "若要重拍参数，请提供未编辑的相机原片。"}
    try:
        seconds = exif_number(exif["ExposureTime"])
        aperture = exif_number(exif["FNumber"])
        iso = float(exif_number(exif.get("ISOSpeedRatings") or exif["PhotographicSensitivity"]))
        if not (1 / 4000 <= seconds <= 30 and aperture > 0 and iso > 0):
            raise ValueError("EXIF 不在有效范围")
    except (KeyError, ValueError, ZeroDivisionError, OverflowError):
        return {"status": "missing_exif", "ev": None,
                "text": "这张缺少可信的 Z30 快门、光圈或 ISO EXIF，不能据此报重拍参数；请提供相机直出原文件。"}

    labels = parse_observation(observation)
    from histogram import measure_subject

    subject = measure_subject(metrics, labels)
    regions = metrics.get("regions", {})
    highlight = (None if labels["highlight_kind"] == "点光源" else
                 regions.get("highlight"))
    if not subject or labels["subject_exposure"] == "不确定":
        return {"status": "uncertain", "ev": None,
                "text": "已读取 Z30 参数，但无法从主体采样区可靠分离主体和背景；"
                        "仅凭全图直方图不能确定正常曝光。请提供更清晰的主体试拍或指出主体位置。"}

    subject_p50 = subject["code"]
    highlight_p99 = (highlight or metrics)["luminance_percentiles"]["p99"]
    clip = max((highlight or metrics)["channel_clip_percent"].values())
    tone = labels["tone"]
    state = labels["subject_exposure"]

    highlight_label = ("无" if labels["highlight_kind"] == "点光源" else
                       labels["highlight"])

    if state == "合适":
        if highlight and (highlight_label == "纯白" or clip > 1):
            ev = -1 / 3
            return {"status": "decrease", "ev": ev,
                    "text": ("主体亮度可用，但重要高光已出现大片近白；"
                             f"下一张先减少约 0.3 EV：{_camera_setting(exif, ev)}"
                             "再检查高光纹理与主体是否仍可接受。")}
        return {"status": "hold", "ev": 0.0,
                "text": (f"主体亮度可用；主体采样亮度={subject_p50:.0f}"
                         f"（区域内 P{subject['percentile']:.0f}，仍需核对采样是否命中主体）。"
                         "保持本张快门、光圈和 ISO；不必为了把全图直方图居中而改曝光。")}

    if state == "偏暗":
        # 目标只是下一张的起点，宽容差比硬性 P50 更重要。
        target = {"高调": 180, "低调": 75}.get(tone, 120)
        requested = max(1 / 3, math.log2(_linear(target) / max(_linear(subject_p50), 1e-5)))
        ev = _third_stop(requested)
        if highlight_label in ("纯白", "接近纯白") or (highlight and clip > 1):
            return {"status": "tradeoff", "ev": 0.0,
                    "text": "主体偏暗，但重要高光已接近或达到纯白；不建议整体向右曝光。先改变主体与背景光比，或接受高光/主体的取舍。"}
        if highlight_label != "无":
            headroom = math.log2(_linear(245) / max(_linear(highlight_p99), 1e-5)) - 0.15
            ev = min(ev, max(0.0, math.floor(headroom * 3) / 3))
        if ev < 1 / 3:
            return {"status": "tradeoff", "ev": 0.0,
                    "text": "主体偏暗，但重要高光几乎没有可确认的 JPEG 余量；不建议直接整体加曝。可改变光比后再拍。"}
        return {"status": "increase", "ev": ev,
                "text": (f"主体偏暗（采样亮度={subject_p50:.0f}），重要高光仍有余量。"
                         f"下一张先增加约 {ev:.1f} EV：{_camera_setting(exif, ev)}"
                         "拍后检查主体是否够亮、重要高光是否仍有纹理；这是试拍起点，不是保证值。")}

    if state == "偏亮":
        target = {"高调": 200, "低调": 75}.get(tone, 140)
        requested = min(-1 / 3, math.log2(_linear(target) / max(_linear(subject_p50), 1e-5)))
        ev = _third_stop(requested)
        return {"status": "decrease", "ev": ev,
                "text": (f"主体偏亮（采样亮度={subject_p50:.0f}）。"
                         f"下一张先减少约 {abs(ev):.1f} EV：{_camera_setting(exif, ev)}"
                         "拍后检查主体亮部是否恢复质感；高调场景不必强求直方图居中。")}
    return {"status": "uncertain", "ev": None, "text": "无法确定主体曝光状态，请重新拍摄一张可辨认主体的原始 JPEG。"}
