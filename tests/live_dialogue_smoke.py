"""可选真实 API 冒烟测试：只上传程序生成的图，不读取用户照片。"""

import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from config import API_KEY
from conversation import reply
from photo_workflow import WorkflowState


def synthetic_corridor(path: Path, brightness: int, shutter: int) -> None:
    image = Image.new("RGB", (320, 200), (brightness, brightness, brightness))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 0), (320, 0), (210, 80), (110, 80)],
                 fill=(brightness + 10,) * 3)
    draw.polygon([(0, 200), (320, 200), (210, 80), (110, 80)],
                 fill=(max(brightness - 12, 0),) * 3)
    for x in (30, 80, 240, 290):
        draw.line([(x, 200), (160, 80)], fill=(min(brightness + 65, 255),) * 3, width=3)
    exif = Image.Exif()
    exif[33434] = (1, shutter)
    exif[33437] = (18, 10)
    exif[34855] = 50
    image.save(path, exif=exif)


def main() -> None:
    if not API_KEY:
        raise SystemExit("DEEPSEEK_API_KEY is not configured")
    with tempfile.TemporaryDirectory() as folder:
        dark = Path(folder) / "synthetic_dark.jpg"
        normal = Path(folder) / "synthetic_normal.jpg"
        synthetic_corridor(dark, 40, 8000)
        synthetic_corridor(normal, 140, 600)
        state = WorkflowState()
        results = []
        for label, user_input in [
            ("plan", "我想拍一张室外建筑照片"),
            ("composition_question", "我这样构图怎么样"),
            ("inline_scene_composition", f"现在这样呢/scene {dark}"),
            ("exact_exif", "这张的参数是什么"),
            ("new_scene_exposure", f"这张画面太暗吗/scene {normal}"),
            ("edit_and_verify", f"/edit {normal}"),
        ]:
            try:
                answer, state = reply(user_input, state)
                checks = {
                    "plan": lambda value: bool(value.strip()),
                    "composition_question": lambda value: "/scene 照片完整路径" in value,
                    "inline_scene_composition": lambda value: "构图：" in value and "曝光：" not in value,
                    "exact_exif": lambda value: "1/8000 秒" in value and "ISO 50" in value,
                    "new_scene_exposure": lambda value: "1/600 秒" in value and "1/8000" not in value,
                    "edit_and_verify": lambda value: "修前→修后" in value and "近白" in value,
                }
                if not checks[label](answer):
                    raise AssertionError(f"{label} did not meet its minimum response criteria")
                if label == "edit_and_verify":
                    assert normal.with_name("synthetic_normal_edited.jpg").is_file()
                results.append({"case": label, "ok": True, "answer": answer[:500]})
            except Exception as exc:
                results.append({"case": label, "ok": False,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:300]})
                break
        print(json.dumps(results, ensure_ascii=True))


if __name__ == "__main__":
    main()
