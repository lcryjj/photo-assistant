"""浏览用户的 XMP 预设；仅索引文件，不复制或修改原始预设。"""

from dataclasses import dataclass
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from config import ROOT_DIR


CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


@dataclass(frozen=True)
class PresetEntry:
    identifier: str
    name: str
    group: str
    path: Path


@dataclass(frozen=True)
class Preset:
    entry: PresetEntry
    settings: dict[str, str]
    curves: dict[str, tuple[tuple[float, float], ...]]


def preset_root() -> Path:
    """默认读取助手内置预设库；可用 PHOTO_PRESET_DIR 覆盖。"""
    configured = os.environ.get("PHOTO_PRESET_DIR")
    return (Path(configured).expanduser().resolve() if configured else
            (Path(ROOT_DIR) / "preset_library" / "presets").resolve())


def catalog(root: str | Path | None = None) -> list[PresetEntry]:
    base = Path(root).expanduser().resolve() if root else preset_root()
    if not base.is_dir():
        raise FileNotFoundError(f"预设文件夹不存在：{base}。可设置 PHOTO_PRESET_DIR。")
    entries = []
    for path in base.rglob("*.xmp"):
        if not path.is_file() or not path.resolve().is_relative_to(base):
            continue
        relative = path.relative_to(base)
        entries.append(PresetEntry(
            identifier=relative.with_suffix("").as_posix(),
            name=path.stem,
            group=relative.parent.as_posix() if relative.parent != Path(".") else "未分类",
            path=path,
        ))
    return sorted(entries, key=lambda item: item.identifier.casefold())


def resolve_preset(query: str, root: str | Path | None = None) -> PresetEntry:
    """精确 ID 优先；短名称只在唯一匹配时可直接使用。"""
    needle = query.strip().strip('"\'').replace("\\", "/").removesuffix(".xmp").casefold()
    if not needle:
        raise ValueError("请给出预设名称；输入 /presets 先浏览。")
    items = catalog(root)
    exact = [item for item in items if item.identifier.casefold() == needle]
    if len(exact) == 1:
        return exact[0]
    named = [item for item in items if item.name.casefold() == needle]
    if len(named) == 1:
        return named[0]
    matches = named or [item for item in items if needle in item.identifier.casefold()]
    if not matches:
        raise ValueError(f"没有找到预设“{query}”；输入 /presets 关键词 查看可选名称。")
    examples = "、".join(item.identifier for item in matches[:5])
    raise ValueError(f"“{query}”匹配 {len(matches)} 个预设，请用完整名称：{examples}")


def load_preset(entry: PresetEntry) -> Preset:
    """解析 Adobe XMP 参数和点曲线；XML 不执行外部资源。"""
    try:
        root = ET.parse(entry.path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"预设 XML 无法解析：{entry.identifier}") from exc
    descriptions = root.findall(f".//{{{RDF}}}Description")
    description = next((node for node in descriptions
                        if any(key.startswith("{" + CRS + "}") for key in node.attrib)), None)
    if description is None:
        raise ValueError(f"预设没有 Camera Raw 参数：{entry.identifier}")
    settings = {key.removeprefix("{" + CRS + "}"): value
                for key, value in description.attrib.items()
                if key.startswith("{" + CRS + "}")}
    curves = {}
    for name in ("ToneCurvePV2012", "ToneCurvePV2012Red", "ToneCurvePV2012Green",
                 "ToneCurvePV2012Blue", "ToneCurve", "ToneCurveRed", "ToneCurveGreen",
                 "ToneCurveBlue"):
        sequence = description.find(f"{{{CRS}}}{name}/{{{RDF}}}Seq")
        if sequence is None:
            continue
        points = []
        for item in sequence.findall(f"{{{RDF}}}li"):
            try:
                x, y = (float(part.strip()) for part in (item.text or "").split(",", 1))
            except (ValueError, TypeError):
                continue
            if 0 <= x <= 255 and 0 <= y <= 255:
                points.append((x, y))
        if len(points) >= 2:
            curves[name] = tuple(sorted(points))
    return Preset(entry=entry, settings=settings, curves=curves)
