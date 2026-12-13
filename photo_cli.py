"""独立使用像素分析和基础修图：python photo_cli.py --help。"""

import argparse
import json

from histogram import analyze_histogram, summarize_histogram
from image_input import image_info
from photo_editing import EditRecipe, apply_edit
from preset_library import apply_preset, catalog, load_preset, resolve_preset


def main() -> None:
    parser = argparse.ArgumentParser(description="照片检查与非破坏式基础修图")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="读取图像、EXIF 和真实像素直方图")
    inspect.add_argument("path")
    inspect.add_argument("--full-histogram", action="store_true", help="输出全部 256 档计数")
    edit = sub.add_parser("edit", help="对照片做基础调整并另存新文件")
    edit.add_argument("path")
    edit.add_argument("--output")
    edit.add_argument("--exposure-ev", type=float, default=0.0)
    edit.add_argument("--contrast", type=float, default=1.0)
    edit.add_argument("--saturation", type=float, default=1.0)
    edit.add_argument("--warmth", type=float, default=0.0)
    edit.add_argument("--preset", help="完整预设名，如 日系小清新/01日系基础色；不可与滑块参数混用")
    presets = sub.add_parser("presets", help="浏览 XMP 预设库")
    presets.add_argument("query", nargs="?", default="")
    args = parser.parse_args()
    if args.command == "inspect":
        info = image_info(args.path)
        histogram = analyze_histogram(args.path)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        print(summarize_histogram(histogram))
        if args.full_histogram:
            print(json.dumps(histogram["histograms"], ensure_ascii=False))
    elif args.command == "presets":
        items = catalog()
        if args.query:
            items = [item for item in items if args.query.casefold() in item.identifier.casefold()]
            for item in items[:30]:
                print(item.identifier)
            if len(items) > 30:
                print(f"另有 {len(items) - 30} 项，请缩小关键词。")
        else:
            groups = {}
            for item in items:
                groups[item.group] = groups.get(item.group, 0) + 1
            for group, count in sorted(groups.items()):
                print(f"{group}: {count}")
            print(f"共 {len(items)} 个预设。")
    elif args.preset:
        if (args.exposure_ev != 0 or args.contrast != 1 or
                args.saturation != 1 or args.warmth != 0):
            parser.error("--preset 不可与基础滑块参数混用")
        preset = load_preset(resolve_preset(args.preset))
        result = apply_preset(args.path, preset, args.output)
        print(result.output)
        print("已近似应用：" + "、".join(result.applied))
        print("未等价复现：" + ("、".join(result.not_reproduced) or "无明确未执行项"))
    else:
        recipe = EditRecipe(args.exposure_ev, args.contrast,
                            args.saturation, args.warmth)
        print(apply_edit(args.path, recipe, args.output))


if __name__ == "__main__":
    main()
