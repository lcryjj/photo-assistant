"""可复现的基础修图操作，直接改变图片像素。"""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from image_input.reader import _open_image
from image_input.provenance import edited_exif


@dataclass(frozen=True)
class EditRecipe:
    exposure_ev: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    warmth: float = 0.0

    def validate(self) -> None:
        limits = {"exposure_ev": (-2.0, 2.0), "contrast": (0.5, 1.5),
                  "saturation": (0.5, 1.5), "warmth": (-0.3, 0.3)}
        for name, (minimum, maximum) in limits.items():
            value = getattr(self, name)
            if not minimum <= value <= maximum:
                raise ValueError(f"{name} 应在 {minimum}～{maximum} 之间")


def _warm(image: Image.Image, amount: float) -> Image.Image:
    if amount == 0:
        return image
    red, green, blue = image.split()
    red = red.point(lambda value: min(255, max(0, round(value * (1 + amount)))))
    blue = blue.point(lambda value: min(255, max(0, round(value * (1 - amount)))))
    return Image.merge("RGB", (red, green, blue))


def _exposure(image: Image.Image, ev: float) -> Image.Image:
    """在近似线性 sRGB 中按档位调整曝光。"""
    if ev == 0:
        return image
    lut = []
    factor = 2 ** ev
    for value in range(256):
        encoded = value / 255
        linear = encoded / 12.92 if encoded <= 0.04045 else ((encoded + 0.055) / 1.055) ** 2.4
        adjusted = min(1.0, linear * factor)
        output = (12.92 * adjusted if adjusted <= 0.0031308 else
                  1.055 * adjusted ** (1 / 2.4) - 0.055)
        lut.append(round(output * 255))
    return image.point(lut * 3)


def apply_edit(source: str | Path, recipe: EditRecipe,
               output: str | Path | None = None) -> Path:
    """应用全局曝光、对比、饱和度和色温倾向；不覆盖原片或已有文件。"""
    recipe.validate()
    source_path = Path(source).expanduser().resolve()
    if output:
        output_path = Path(output).expanduser().resolve()
    else:
        output_path = source_path.with_name(f"{source_path.stem}_edited{source_path.suffix}")
        version = 2
        while output_path.exists():
            output_path = source_path.with_name(
                f"{source_path.stem}_edited_{version}{source_path.suffix}")
            version += 1
    if source_path == output_path:
        raise ValueError("输出路径不能与原片相同")
    if output_path.exists():
        raise FileExistsError(f"输出文件已存在：{output_path}")
    if output_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("输出格式仅支持 JPEG、PNG 或 WebP")

    with _open_image(source_path) as original:
        image = ImageOps.exif_transpose(original)
        icc = original.info.get("icc_profile")
        exif = edited_exif(image, "photo_edit")
        alpha = image.getchannel("A") if "A" in image.getbands() else None
        image = image.convert("RGB")
        image = _exposure(image, recipe.exposure_ev)
        image = ImageEnhance.Contrast(image).enhance(recipe.contrast)
        image = ImageEnhance.Color(image).enhance(recipe.saturation)
        image = _warm(image, recipe.warmth)
        if alpha is not None and output_path.suffix.lower() in {".png", ".webp"}:
            image.putalpha(alpha)
        save_options = {"icc_profile": icc} if icc else {}
        if exif:
            save_options["exif"] = exif
        if output_path.suffix.lower() in {".jpg", ".jpeg"}:
            save_options.update(format="JPEG", quality=94, subsampling=0)
        elif output_path.suffix.lower() == ".webp":
            save_options.update(format="WEBP", quality=94)
        else:
            save_options.update(format="PNG")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, **save_options)
    return output_path
