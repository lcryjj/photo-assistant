"""记录本助手的像素处理，区分已编辑与无法确认编辑历史的文件。"""

import json
from pathlib import Path
import re


def edited_exif(image, operation: str) -> bytes:
    """保留拍摄 EXIF，并给新输出写入持久的处理标记。"""
    exif = image.getexif()
    exif[305] = f"Photography Assistant / {operation}"
    return exif.tobytes()


def editing_provenance(path: str | Path, exif: dict) -> dict:
    software = str(exif.get("Software", ""))
    if re.search(r"Photography Assistant|Lightroom|Photoshop|Camera Raw|GIMP|"
                 r"darktable|RawTherapee|Snapseed|Capture One|Affinity Photo", software, re.I):
        return {"status": "edited", "evidence": f"处理软件标记：{software}"}

    # 兼容添加 Software 标记之前生成的曝光修正版，不读取 sidecar 指向的源文件。
    source = Path(path).expanduser().resolve()
    sidecar = source.with_suffix(".curve.json")
    try:
        if sidecar.is_file() and sidecar.stat().st_size <= 1024 * 1024:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
            if (isinstance(record, dict) and
                    record.get("type") == "auto_exposure_luminance_curve" and
                    isinstance(record.get("output"), str) and
                    Path(record["output"]).expanduser().resolve() == source):
                return {"status": "edited", "evidence": "存在对应的曝光曲线处理记录"}
    except (OSError, ValueError, RuntimeError):
        pass
    return {"status": "unknown", "evidence": "未发现已知处理标记；EXIF 不能证明相机直出"}
