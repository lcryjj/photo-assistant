"""依据主体与高光的 JPEG 实测值生成单调曝光曲线，并一次性应用。"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

from histogram import measure_subject
from image_input.reader import _open_image
from image_input.provenance import edited_exif


@dataclass(frozen=True)
class CurvePlan:
    points: tuple[tuple[float, float], ...]
    target_code: float
    source_code: float
    requested_ev: float
    tone: str
    state: str
    subject_percentile: float = 50.0
    subject_region_name: str = "subject"


@dataclass(frozen=True)
class CurveResult:
    output: Path
    curve_file: Path
    plan: CurvePlan


def _to_linear(code: float | np.ndarray) -> float | np.ndarray:
    value = np.asarray(code) / 255.0
    linear = np.where(value <= 0.04045, value / 12.92,
                      ((value + 0.055) / 1.055) ** 2.4)
    return float(linear) if np.ndim(linear) == 0 else linear


def _to_encoded(linear: float | np.ndarray) -> float | np.ndarray:
    value = np.clip(linear, 0.0, 1.0)
    encoded = np.where(value <= 0.0031308, value * 12.92,
                       1.055 * np.power(value, 1 / 2.4) - 0.055)
    result = encoded * 255.0
    return float(result) if np.ndim(result) == 0 else result


def code_ev_error(actual_code: float, target_code: float) -> float:
    """以线性 sRGB 近似量化主体相对目标的剩余档位，非传感器测光误差。"""
    return math.log2(max(_to_linear(target_code), 1e-6) /
                     max(_to_linear(actual_code), 1e-6))


def _percentile(histogram: list[int], percentile: float) -> float:
    counts = np.cumsum(histogram)
    if counts[-1] <= 0:
        return 0.0
    return float(np.searchsorted(counts, counts[-1] * percentile / 100))


def build_exposure_curve(metrics: dict, labels: dict,
                         adjustment_ev: float | None = None) -> CurvePlan:
    """仅在主体可定位且视觉判断明确时建立曲线；不把高低调强制拉成中灰。"""
    regions = metrics.get("regions", {})
    subject = measure_subject(metrics, labels)
    state = labels.get("subject_exposure", "不确定")
    tone = labels.get("tone", "不确定")
    if not subject or state not in {"偏暗", "偏亮", "合适"}:
        raise ValueError("无法可靠定位并判断主体，不能仅凭全图直方图自动拉曝光曲线。")
    source = float(subject["code"])
    if state == "合适" and adjustment_ev is None:
        raise ValueError("主体曝光已可用，不需要自动拉曲线；如需风格调色请使用后期助手。")
    if source <= 2 or source >= 253:
        raise ValueError("主体大面积接近纯黑或纯白，JPEG 已缺少可靠层次，无法安全生成曝光曲线。")
    if adjustment_ev is not None:
        if not -2 <= adjustment_ev <= 2 or adjustment_ev == 0:
            raise ValueError("指定的亮度调整须在 -2 到 +2 EV 之间且不能为零。")
        target = float(_to_encoded(_to_linear(source) * 2 ** adjustment_ev))
        state = "偏暗" if adjustment_ev > 0 else "偏亮"
    elif state == "偏暗":
        target = {"高调": 180.0, "低调": 75.0}.get(tone, 120.0)
        if source >= target:
            raise ValueError("视觉判断与主体像素亮度矛盾，不能可靠生成提亮曲线。")
    else:
        target = {"高调": 200.0, "低调": 75.0}.get(tone, 140.0)
        if source <= target:
            raise ValueError("视觉判断与主体像素亮度矛盾，不能可靠生成压暗曲线。")

    requested = adjustment_ev if adjustment_ev is not None else code_ev_error(source, target)
    # 极端 JPEG 不强拉到目标；最多调整 3 EV，并让结果核验说明是否达标。
    change = max(-3.0, min(3.0, requested))
    bounded_target = float(_to_encoded(_to_linear(source) * 2 ** change))
    histogram = metrics["histograms"]["luminance"]
    high = _percentile(histogram, 95)
    if labels.get("highlight_kind") != "点光源" and "highlight" in regions:
        high = max(high, _percentile(
            regions["highlight"]["histograms"]["luminance"], 95))
    high = min(254.0, max(source + 10.0, high))
    if state == "偏暗":
        # 留住亮部纹理；若目标已经超过亮部起点，就平滑抬起该起点。
        high_output = max(high, bounded_target + 2.0)
    else:
        high_output = high
    high_output = min(254.0, high_output)
    if bounded_target >= high_output:
        bounded_target = high_output - 2.0
    if high >= 254.0 or high <= source:
        points = ((0.0, 0.0), (source, bounded_target), (255.0, 255.0))
    else:
        points = ((0.0, 0.0), (source, bounded_target),
                  (high, high_output), (255.0, 255.0))
    return CurvePlan(points, target, source, requested, tone, state,
                     subject["percentile"], subject["region_name"])


def _monotone_curve(points: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Fritsch–Carlson 单调三次插值，避免曲线过冲和高光反转。"""
    x = np.array([point[0] for point in points], dtype=np.float64)
    y = np.array([point[1] for point in points], dtype=np.float64)
    spacing = np.diff(x)
    if np.any(spacing <= 0) or np.any(np.diff(y) < 0):
        raise ValueError("曝光曲线控制点必须严格按输入递增，输出不能倒转。")
    slope = np.diff(y) / spacing
    tangent = np.zeros_like(x)
    tangent[0], tangent[-1] = slope[0], slope[-1]
    for i in range(1, len(x) - 1):
        if slope[i - 1] > 0 and slope[i] > 0:
            tangent[i] = (spacing[i - 1] + spacing[i]) / (
                spacing[i - 1] / slope[i - 1] + spacing[i] / slope[i])
    for i, value in enumerate(slope):
        if value == 0:
            tangent[i] = tangent[i + 1] = 0
            continue
        a, b = tangent[i] / value, tangent[i + 1] / value
        magnitude = a * a + b * b
        if magnitude > 9:
            factor = 3 / math.sqrt(magnitude)
            tangent[i] = factor * a * value
            tangent[i + 1] = factor * b * value
    sample = np.linspace(0, 255, 4096, dtype=np.float64)
    segment = np.clip(np.searchsorted(x, sample, side="right") - 1, 0, len(x) - 2)
    width = x[segment + 1] - x[segment]
    t = (sample - x[segment]) / width
    result = ((2 * t ** 3 - 3 * t ** 2 + 1) * y[segment] +
              (t ** 3 - 2 * t ** 2 + t) * width * tangent[segment] +
              (-2 * t ** 3 + 3 * t ** 2) * y[segment + 1] +
              (t ** 3 - t ** 2) * width * tangent[segment + 1])
    return np.clip(result, 0, 255)


def _output_paths(source: Path, output: str | Path | None) -> tuple[Path, Path]:
    if output:
        destination = Path(output).expanduser().resolve()
    else:
        destination = source.with_name(f"{source.stem}_exposure_curve.jpg")
        version = 2
        while destination.exists() or destination.with_suffix(".curve.json").exists():
            destination = source.with_name(f"{source.stem}_exposure_curve_{version}.jpg")
            version += 1
    curve_file = destination.with_suffix(".curve.json")
    if destination == source:
        raise ValueError("输出路径不能与原片相同。")
    if destination.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("曝光曲线输出目前只支持 JPEG。")
    if destination.exists() or curve_file.exists():
        raise FileExistsError(f"输出照片或曲线文件已存在：{destination} / {curve_file}")
    return destination, curve_file


def apply_exposure_curve(source: str | Path, plan: CurvePlan,
                         output: str | Path | None = None) -> CurveResult:
    """高精度单次映射亮度，保留原片；曲线点和目标另存 JSON。"""
    source_path = Path(source).expanduser().resolve()
    destination, curve_file = _output_paths(source_path, output)
    table = _monotone_curve(plan.points)
    sample = np.linspace(0, 255, len(table))
    with _open_image(source_path) as original:
        oriented = ImageOps.exif_transpose(original)
        exif = edited_exif(oriented, "exposure_curve")
        icc = original.info.get("icc_profile")
        image = oriented.convert("RGB")
        if icc:
            try:
                profile = ImageCms.ImageCmsProfile(BytesIO(icc))
                standard = ImageCms.createProfile("sRGB")
                image = ImageCms.profileToProfile(image, profile, standard, outputMode="RGB")
                icc = ImageCms.ImageCmsProfile(standard).tobytes()
            except (OSError, ValueError) as exc:
                raise ValueError("照片内嵌 ICC 色彩配置文件无法解析，已停止以免错误调色。") from exc
        result = Image.new("RGB", image.size)
        for top in range(0, image.height, 256):
            bottom = min(top + 256, image.height)
            pixels = np.asarray(image.crop((0, top, image.width, bottom)),
                                dtype=np.float32) / 255.0
            linear = np.where(pixels <= 0.04045, pixels / 12.92,
                              ((pixels + 0.055) / 1.055) ** 2.4)
            luminance = (linear[:, :, 0] * 0.2126 + linear[:, :, 1] * 0.7152 +
                         linear[:, :, 2] * 0.0722)
            code = _to_encoded(luminance)
            mapped = np.interp(code, sample, table)
            new_luminance = _to_linear(mapped)
            gain = np.clip(new_luminance / np.maximum(luminance, 1e-6), 0.0, 8.0)
            adjusted = np.clip(linear * gain[:, :, None], 0, 1)
            encoded = np.where(adjusted <= 0.0031308, adjusted * 12.92,
                               1.055 * np.power(adjusted, 1 / 2.4) - 0.055)
            tile = Image.fromarray(np.rint(encoded * 255).astype(np.uint8), "RGB")
            result.paste(tile, (0, top))
        options = {"format": "JPEG", "quality": 95, "subsampling": 0}
        if exif:
            options["exif"] = exif
        if icc:
            options["icc_profile"] = icc
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.save(destination, **options)
    curve_file.write_text(json.dumps({
        "type": "auto_exposure_luminance_curve",
        "source": str(source_path),
        "output": str(destination),
        "points_0_255": plan.points,
        "source_subject_code": plan.source_code,
        "estimated_target_code": plan.target_code,
        "subject_percentile": plan.subject_percentile,
        "subject_region_name": plan.subject_region_name,
        "requested_subject_ev": plan.requested_ev,
        "tone": plan.tone,
        "subject_exposure": plan.state,
        "note": "此 JSON 记录本助手的曲线，不是 Lightroom XMP；EV 为 JPEG 主体亮度估计。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return CurveResult(destination, curve_file, plan)
