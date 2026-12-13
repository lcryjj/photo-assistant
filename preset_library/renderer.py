"""把 XMP 中可表达的全局参数近似渲染到 JPEG；不是 Adobe 原生引擎。"""

from dataclasses import dataclass
import colorsys
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from image_input.reader import _open_image
from image_input.provenance import edited_exif
from .catalog import Preset


@dataclass(frozen=True)
class PresetResult:
    output: Path
    preset_id: str
    applied: tuple[str, ...]
    not_reproduced: tuple[str, ...]


def _number(settings: dict[str, str], name: str, default: float = 0.0,
            minimum: float = -100.0, maximum: float = 100.0) -> float:
    try:
        value = float(settings.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value)) if math.isfinite(value) else default


def _lut(image: Image.Image, values: np.ndarray) -> Image.Image:
    table = np.clip(np.rint(values), 0, 255).astype(np.uint8).tolist()
    return image.point(table * 3)


def _exposure(image: Image.Image, ev: float) -> Image.Image:
    code = np.arange(256, dtype=np.float64) / 255
    linear = np.where(code <= 0.04045, code / 12.92,
                      ((code + 0.055) / 1.055) ** 2.4)
    adjusted = np.minimum(1, linear * 2 ** ev)
    encoded = np.where(adjusted <= 0.0031308, adjusted * 12.92,
                       1.055 * adjusted ** (1 / 2.4) - 0.055)
    return _lut(image, encoded * 255)


def _basic_tone(image: Image.Image, settings: dict[str, str]) -> tuple[Image.Image, bool]:
    contrast = _number(settings, "Contrast2012", _number(settings, "Contrast"))
    highlights = _number(settings, "Highlights2012")
    shadows = _number(settings, "Shadows2012")
    whites = _number(settings, "Whites2012")
    blacks = _number(settings, "Blacks2012")
    if not any((contrast, highlights, shadows, whites, blacks)):
        return image, False
    x = np.arange(256, dtype=np.float64) / 255
    y = (x - 0.5) * (1 + contrast / 200) + 0.5
    y += highlights / 100 * 0.7 * x ** 2 * (1 - x)
    y += shadows / 100 * 0.7 * (1 - x) ** 2 * x
    y += whites / 100 * 0.65 * x ** 4 * (1 - x)
    y += blacks / 100 * 0.65 * (1 - x) ** 4 * x
    return _lut(image, y * 255), True


def _curves(image: Image.Image, preset: Preset) -> tuple[Image.Image, bool]:
    curves = preset.curves
    applied = False
    for names, band in (
        (("ToneCurvePV2012", "ToneCurve"), None),
        (("ToneCurvePV2012Red", "ToneCurveRed"), 0),
        (("ToneCurvePV2012Green", "ToneCurveGreen"), 1),
        (("ToneCurvePV2012Blue", "ToneCurveBlue"), 2),
    ):
        points = next((curves[name] for name in names if name in curves), None)
        if not points or points == ((0.0, 0.0), (255.0, 255.0)):
            continue
        table = np.interp(np.arange(256), [point[0] for point in points],
                          [point[1] for point in points])
        if band is None:
            image = _lut(image, table)
        else:
            channels = list(image.split())
            channels[band] = channels[band].point(np.clip(np.rint(table), 0, 255).astype(np.uint8).tolist())
            image = Image.merge("RGB", channels)
        applied = True
    return image, applied


def _relative_white_balance(image: Image.Image, settings: dict[str, str]) -> tuple[Image.Image, bool]:
    temperature = _number(settings, "IncrementalTemperature")
    tint = _number(settings, "IncrementalTint")
    if not temperature and not tint:
        return image, False
    red, green, blue = image.split()
    red_factor = 1 + temperature / 500 + tint / 1000
    green_factor = 1 - tint / 700
    blue_factor = 1 - temperature / 500 + tint / 1000
    def scale(channel: Image.Image, factor: float) -> Image.Image:
        return channel.point([max(0, min(255, round(value * factor))) for value in range(256)])
    return Image.merge("RGB", (scale(red, red_factor), scale(green, green_factor),
                               scale(blue, blue_factor))), True


_HUES = (("Red", 0, 35), ("Orange", 21, 25), ("Yellow", 43, 27),
         ("Green", 85, 43), ("Aqua", 128, 31), ("Blue", 170, 39),
         ("Purple", 199, 27), ("Magenta", 227, 31))


def _hsl(image: Image.Image, settings: dict[str, str]) -> tuple[Image.Image, bool]:
    controls = []
    for name, center, width in _HUES:
        values = (_number(settings, f"HueAdjustment{name}"),
                  _number(settings, f"SaturationAdjustment{name}"),
                  _number(settings, f"LuminanceAdjustment{name}"))
        if any(values):
            controls.append((center, width, values))
    if not controls:
        return image, False
    result = Image.new("RGB", image.size)
    for top in range(0, image.height, 256):
        bottom = min(top + 256, image.height)
        tile = np.array(image.crop((0, top, image.width, bottom)).convert("HSV"),
                        dtype=np.uint8, copy=True)
        hue = tile[:, :, 0].astype(np.float32)
        saturation = tile[:, :, 1].astype(np.float32)
        value = tile[:, :, 2].astype(np.float32)
        hue_delta = np.zeros_like(hue)
        sat_delta = np.zeros_like(hue)
        lum_delta = np.zeros_like(hue)
        for center, width, (h_shift, s_shift, l_shift) in controls:
            distance = np.abs((hue - center + 128) % 256 - 128)
            weight = np.clip(1 - distance / width, 0, 1)
            hue_delta += weight * h_shift * (30 / 100) * (256 / 360)
            sat_delta += weight * s_shift / 100
            lum_delta += weight * l_shift / 100 * 0.35
        tile[:, :, 0] = np.mod(hue + hue_delta, 256).astype(np.uint8)
        tile[:, :, 1] = np.clip(saturation * (1 + sat_delta), 0, 255).astype(np.uint8)
        tile[:, :, 2] = np.clip(value * (1 + lum_delta), 0, 255).astype(np.uint8)
        result.paste(Image.fromarray(tile, mode="HSV").convert("RGB"), (0, top))
    return result, True


def _vignette(image: Image.Image, settings: dict[str, str]) -> tuple[Image.Image, bool]:
    amount = _number(settings, "PostCropVignetteAmount", _number(settings, "VignetteAmount"))
    if not amount:
        return image, False
    midpoint = _number(settings, "PostCropVignetteMidpoint", 50, 0, 99) / 100
    width, height = image.size
    x = (np.arange(width, dtype=np.float32) - (width - 1) / 2) / max(width / 2, 1)
    result = Image.new("RGB", image.size)
    for top in range(0, height, 256):
        bottom = min(top + 256, height)
        y = (np.arange(top, bottom, dtype=np.float32) - (height - 1) / 2) / max(height / 2, 1)
        radius = np.sqrt((x[None, :] ** 2 + y[:, None] ** 2) / 2)
        edge = np.clip((radius - midpoint) / max(1 - midpoint, 0.01), 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        pixels = np.asarray(image.crop((0, top, width, bottom)), dtype=np.float32)
        pixels = np.clip(pixels * (1 + amount / 100 * 0.7 * edge[:, :, None]), 0, 255)
        result.paste(Image.fromarray(pixels.astype(np.uint8), mode="RGB"), (0, top))
    return result, True


def _split_toning(image: Image.Image, settings: dict[str, str]) -> tuple[Image.Image, bool]:
    shadow_sat = _number(settings, "SplitToningShadowSaturation", 0, 0, 100)
    highlight_sat = _number(settings, "SplitToningHighlightSaturation", 0, 0, 100)
    if not shadow_sat and not highlight_sat:
        return image, False
    shadow_hue = _number(settings, "SplitToningShadowHue", 0, 0, 360)
    highlight_hue = _number(settings, "SplitToningHighlightHue", 0, 0, 360)
    balance = _number(settings, "SplitToningBalance")
    shadow_color = np.array(colorsys.hsv_to_rgb(shadow_hue / 360, 1, 1), dtype=np.float32)
    highlight_color = np.array(colorsys.hsv_to_rgb(highlight_hue / 360, 1, 1), dtype=np.float32)
    shadow_color -= shadow_color.mean()
    highlight_color -= highlight_color.mean()
    pivot = 0.5 - balance / 300
    result = Image.new("RGB", image.size)
    for top in range(0, image.height, 256):
        bottom = min(top + 256, image.height)
        pixels = np.asarray(image.crop((0, top, image.width, bottom)), dtype=np.float32)
        luminance = (pixels[:, :, 0] * 0.2126 + pixels[:, :, 1] * 0.7152 +
                     pixels[:, :, 2] * 0.0722) / 255
        shadow_weight = np.clip((pivot - luminance) / max(pivot, 0.01), 0, 1)
        highlight_weight = np.clip((luminance - pivot) / max(1 - pivot, 0.01), 0, 1)
        tint = (shadow_weight[:, :, None] * shadow_color * shadow_sat / 100 +
                highlight_weight[:, :, None] * highlight_color * highlight_sat / 100)
        pixels = np.clip(pixels + tint * 70, 0, 255).astype(np.uint8)
        result.paste(Image.fromarray(pixels, mode="RGB"), (0, top))
    return result, True


def _output_path(source: Path, preset: Preset, output: str | Path | None) -> Path:
    if output:
        destination = Path(output).expanduser().resolve()
    else:
        name = re.sub(r'[<>:"/\\|?*]', "_", preset.entry.name)[:40]
        destination = source.with_name(f"{source.stem}_preset_{name}{source.suffix}")
        version = 2
        while destination.exists():
            destination = source.with_name(f"{source.stem}_preset_{name}_{version}{source.suffix}")
            version += 1
    if destination == source:
        raise ValueError("输出路径不能与原片相同")
    if destination.exists():
        raise FileExistsError(f"输出文件已存在：{destination}")
    if destination.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("预设输出格式仅支持 JPEG、PNG 或 WebP")
    return destination


def apply_preset(source: str | Path, preset: Preset,
                 output: str | Path | None = None) -> PresetResult:
    """非破坏式应用受支持的 XMP 全局参数，并明确返回未复现项。"""
    source_path = Path(source).expanduser().resolve()
    destination = _output_path(source_path, preset, output)
    settings = preset.settings
    applied = []
    with _open_image(source_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        icc = original.info.get("icc_profile")
        exif = edited_exif(image, "preset")
        ev = _number(settings, "Exposure2012", _number(settings, "Exposure"), -5, 5)
        if ev:
            image = _exposure(image, ev)
            applied.append(f"曝光 {ev:+g} EV（JPEG 近似）")
        image, changed = _relative_white_balance(image, settings)
        if changed:
            applied.append("相对白平衡")
        image, changed = _basic_tone(image, settings)
        if changed:
            applied.append("对比/高光/阴影/黑白场")
        image, changed = _curves(image, preset)
        if changed:
            applied.append("RGB 点曲线")
        saturation = _number(settings, "Saturation")
        vibrance = _number(settings, "Vibrance")
        if saturation or vibrance:
            image = ImageEnhance.Color(image).enhance(max(0, 1 + saturation / 100 + vibrance / 200))
            applied.append("全局饱和度/自然饱和度")
        image, changed = _hsl(image, settings)
        if changed:
            applied.append("HSL 分色")
        image, changed = _split_toning(image, settings)
        if changed:
            applied.append("分离色调")
        if settings.get("ConvertToGrayscale", "").lower() == "true":
            image = ImageOps.grayscale(image).convert("RGB")
            applied.append("黑白转换")
        image, changed = _vignette(image, settings)
        if changed:
            applied.append("暗角")
        if not applied:
            raise ValueError(f"预设“{preset.entry.identifier}”只有当前渲染器不支持的参数，未生成文件。")
        save_options = {"icc_profile": icc} if icc else {}
        if exif:
            save_options["exif"] = exif
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            save_options.update(format="JPEG", quality=94, subsampling=0)
        elif destination.suffix.lower() == ".webp":
            save_options.update(format="WEBP", quality=94)
        else:
            save_options.update(format="PNG")
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, **save_options)
    ignored = []
    if "Temperature" in settings or "Tint" in settings:
        ignored.append("绝对色温/色调（JPEG 无 RAW 白平衡基准）")
    if settings.get("CameraProfile") or "Look" in settings:
        ignored.append("Adobe 相机配置文件/Look")
    if any(_number(settings, key) for key in
           ("RedHue", "RedSaturation", "GreenHue", "GreenSaturation", "BlueHue", "BlueSaturation")):
        ignored.append("相机校准原色")
    if any(_number(settings, key) for key in
           ("ParametricShadows", "ParametricDarks", "ParametricLights", "ParametricHighlights")):
        ignored.append("参数曲线")
    if any(key.startswith("ColorGrade") and _number(settings, key) for key in settings):
        ignored.append("新式色彩分级")
    if any(_number(settings, key) for key in
           ("Clarity2012", "Dehaze", "Texture", "GrainAmount", "Sharpness")):
        ignored.append("清晰度/去朦胧/颗粒/锐化等细节处理")
    if any(key.startswith(("Lens", "Perspective", "Upright")) and
           _number(settings, key) for key in settings):
        ignored.append("镜头/透视校正")
    if any(tag in settings for tag in ("HasMask", "Masking")):
        ignored.append("局部蒙版")
    return PresetResult(destination, preset.entry.identifier, tuple(applied), tuple(ignored))
