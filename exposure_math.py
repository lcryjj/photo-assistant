"""只做可验证的曝光档位换算，不根据 JPEG 亮度猜唯一正确曝光。"""

from fractions import Fraction
import re


def exif_number(value: str) -> float:
    """解析常见 EXIF 小数、分数和 Pillow 元组字符串。"""
    pair = re.fullmatch(r"\(\s*(-?\d+)\s*,\s*(\d+)\s*\)", str(value))
    return float(Fraction(int(pair[1]), int(pair[2]))) if pair else float(Fraction(str(value)))


def shutter_step_reference(exif: dict | None) -> str:
    """以本张 EXIF 快门为基准，列出 +1～+3 EV 的等价快门。"""
    raw = (exif or {}).get("ExposureTime")
    if not raw:
        return "无可用快门 EXIF；不能给绝对快门值。"
    try:
        seconds = exif_number(raw)
        if seconds <= 0:
            raise ValueError("快门时间必须大于零")
    except (ValueError, ZeroDivisionError, OverflowError):
        return "快门 EXIF 无法解析；不能给绝对快门值。"

    def label(duration: float) -> str:
        return f"1/{round(1 / duration)} 秒" if duration < 1 else f"{duration:g} 秒"

    steps = "；".join(f"+{stops} EV≈{label(seconds * 2 ** stops)}"
                     for stops in (1, 2, 3))
    return (f"本张 {label(seconds)}；{steps}。仅当光圈和 ISO 不变、"
            "且能手动设快门时成立；这些是换算值，不是自动推荐目标。")
