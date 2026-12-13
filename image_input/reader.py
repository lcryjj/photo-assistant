"""读取照片、EXIF，并生成供视觉模型使用的预览。"""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, ExifTags, UnidentifiedImageError

from exposure_math import exif_number
from .provenance import editing_provenance

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}
EXIF_FIELDS = {"DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings",
               "PhotographicSensitivity", "FocalLength", "Model", "Make",
               "WhiteBalance", "ExposureProgram", "ExposureBiasValue",
               "MeteringMode", "LensModel", "LensSpecification", "Software"}


def _open_image(path: str | Path) -> Image.Image:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"照片不存在：{source}")
    try:
        image = Image.open(source)
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"无法读取照片：{source}") from exc
    if image.format not in SUPPORTED_FORMATS:
        image.close()
        raise ValueError("无法读取此图像格式；当前支持 JPEG、PNG、WebP 和 MPO 主画面，RAW 需先导出预览图。")
    if image.format == "MPO":
        # Nikon 的某些 .JPG 内含 MPO 多画面；第 0 帧是全尺寸主画面。
        image.seek(0)
    return image


def image_info(path: str | Path) -> dict:
    """返回照片尺寸、格式和可用 EXIF；不修改原文件。"""
    with _open_image(path) as image:
        exif = {}
        for tag, value in image.getexif().items():
            name = ExifTags.TAGS.get(tag, str(tag))
            if name in EXIF_FIELDS:
                exif[name] = str(value).rstrip("\x00")
        for tag, value in image.getexif().get_ifd(34665).items():
            name = ExifTags.TAGS.get(tag, str(tag))
            if name in EXIF_FIELDS:
                exif[name] = str(value).rstrip("\x00")
        return {"path": str(Path(path).expanduser().resolve()),
                "format": image.format, "width": image.width,
                "height": image.height, "exif": exif,
                "provenance": editing_provenance(path, exif)}


def capture_parameters(exif: dict | None) -> str:
    """只陈述原图元数据；缺失字段不从画面或对话猜测。"""
    exif = exif or {}
    fields = []

    exposure = exif.get("ExposureTime")
    if exposure:
        try:
            seconds = exif_number(exposure)
            shutter = f"1/{round(1 / seconds)} 秒" if 0 < seconds < 1 else f"{seconds:g} 秒"
            fields.append(f"快门 {shutter}")
        except (ValueError, ZeroDivisionError):
            fields.append(f"快门 {exposure}")
    if exif.get("FNumber"):
        try:
            fields.append(f"光圈 f/{exif_number(exif['FNumber']):g}")
        except (ValueError, ZeroDivisionError):
            fields.append(f"光圈 {exif['FNumber']}")
    iso = exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity")
    if iso:
        fields.append(f"ISO {iso}")
    if exif.get("FocalLength"):
        try:
            fields.append(f"焦距 {exif_number(exif['FocalLength']):g} mm")
        except (ValueError, ZeroDivisionError):
            fields.append(f"焦距 {exif['FocalLength']}")
    return "、".join(fields) if fields else "这张照片没有可读取的拍摄参数 EXIF，不能准确反推。"


def image_data_url(path: str | Path, max_side: int = 1600) -> str:
    """把照片缩为 JPEG 预览并编码，供兼容 Chat Completions 的视觉接口使用。"""
    with _open_image(path) as original:
        preview = ImageOps.exif_transpose(original).convert("RGB")
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        preview.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
