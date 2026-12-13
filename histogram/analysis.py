"""从实际像素计算 RGB 与亮度直方图，不由语言模型估计。"""

from pathlib import Path

import numpy as np
from PIL import ImageOps

from image_input.reader import _open_image


def _measure(image) -> dict:
    bands = image.split()
    channels = {name: band.histogram() for name, band in
                zip(("red", "green", "blue"), bands)}
    channels["luminance"] = image.convert("L").histogram()
    count = image.width * image.height
    cumulative = np.cumsum(channels["luminance"])

    def percentile(value: float) -> float:
        return float(np.searchsorted(cumulative, count * value / 100))

    return {
        "pixels": count,
        "histograms": channels,
        "luminance_percentiles": {
            "p01": percentile(1),
            "p50": percentile(50),
            "p99": percentile(99),
        },
        "near_black_percent": round(sum(channels["luminance"][:6]) / count * 100, 2),
        "near_white_percent": round(sum(channels["luminance"][250:]) / count * 100, 2),
        "channel_clip_percent": {
            name: round(sum(channels[name][250:]) / count * 100, 2)
            for name in ("red", "green", "blue")
        },
    }


def analyze_histogram(path: str | Path,
                      regions: dict[str, tuple[int, int, int, int]] | None = None) -> dict:
    """统计 JPEG 像素；可选区域坐标为 0–1000 的归一化矩形。"""
    with _open_image(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        result = _measure(image)
        result["regions"] = {}
        for name, box in (regions or {}).items():
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                continue
            pixel_box = (int(x1 * image.width / 1000), int(y1 * image.height / 1000),
                         max(1, int(x2 * image.width / 1000)),
                         max(1, int(y2 * image.height / 1000)))
            if pixel_box[2] > pixel_box[0] and pixel_box[3] > pixel_box[1]:
                result["regions"][name] = _measure(image.crop(pixel_box))
    return result


def luminance_at_percentile(region: dict, percentile: float) -> float:
    """从真实亮度直方图读取任意分位数。"""
    counts = np.asarray(region["histograms"]["luminance"], dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    return float(np.searchsorted(np.cumsum(counts), total * percentile / 100))


def measure_subject(metrics: dict, labels: dict) -> dict | None:
    """测主体；矩形被极端背景主导时只在视觉确认的方向提取前景分位数。"""
    regions = metrics.get("regions", {})
    name = "subject_sample" if "subject_sample" in regions else "subject"
    region = regions.get(name)
    if not region:
        return None
    middle = region["luminance_percentiles"]["p50"]
    relation = labels.get("subject_relation", "不确定")
    tail = None
    if region["near_black_percent"] >= 70 and middle <= 5:
        if relation != "更亮":
            return None
        tail = "bright"
    elif region["near_white_percent"] >= 70 and middle >= 250:
        if relation != "更暗":
            return None
        tail = "dark"
    if tail is None:
        return {"code": middle, "percentile": 50.0, "region_name": name,
                "mode": "median"}

    counts = np.asarray(region["histograms"]["luminance"], dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return None
    probability = counts / total
    weight = np.cumsum(probability)
    moment = np.cumsum(probability * np.arange(256))
    between = np.divide((moment[-1] * weight - moment) ** 2,
                        weight * (1 - weight), out=np.zeros(256),
                        where=(weight > 0) & (weight < 1))
    threshold = int(np.argmax(between))
    if tail == "bright":
        fraction = float(counts[threshold + 1:].sum() / total)
        percentile = 100 * (1 - fraction / 2)
        code = luminance_at_percentile(region, percentile)
        valid = threshold >= 6 and code - middle >= 10
    else:
        fraction = float(counts[:threshold + 1].sum() / total)
        percentile = 100 * fraction / 2
        code = luminance_at_percentile(region, percentile)
        valid = threshold <= 249 and middle - code >= 10
    if not valid or not 0.01 <= fraction <= 0.45:
        return None
    return {"code": code, "percentile": percentile, "region_name": name,
            "mode": tail, "threshold": threshold, "fraction": fraction}


def summarize_histogram(result: dict) -> str:
    p = result["luminance_percentiles"]
    return (
        f"亮度分位数 P01/P50/P99：{p['p01']:.0f}/{p['p50']:.0f}/{p['p99']:.0f}（0–255）；"
        f"近黑像素 {result['near_black_percent']:.2f}%，近白像素 "
        f"{result['near_white_percent']:.2f}%；RGB 近白比例 "
        + "/".join(f"{result['channel_clip_percent'][c]:.2f}%"
                   for c in ("red", "green", "blue"))
        + "。这是整张照片的分布，不能单独推断主体是否曝光正确。"
    )
