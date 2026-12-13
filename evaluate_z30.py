"""用人工选定的同场景参考照片验证 Z30 重拍 EV 建议。

用法：python evaluate_z30.py manifest.json
manifest 为 JSON 数组，每项含 input、reference，可选 observation。
observation 使用 exposure_engine.VISION_INSTRUCTIONS 的字段格式；不提供时调用
配置的视觉 API 分析 input 照片。此脚本不修改原图。
"""

import argparse
import json
import math
from pathlib import Path

from exposure_engine import VISION_INSTRUCTIONS, assess_z30_jpeg, parse_observation
from exposure_math import exif_number
from histogram import analyze_histogram
from image_input import image_info
from image_input.vision import describe_image


def relative_jpeg_ev(source_exif: dict, reference_exif: dict) -> float:
    """相同场景下的名义 JPEG 亮度档位差；含 ISO，不等于传感器进光量。"""
    def fields(exif: dict) -> tuple[float, float, float]:
        return (exif_number(exif["ExposureTime"]),
                exif_number(exif["FNumber"]),
                exif_number(exif.get("ISOSpeedRatings") or exif["PhotographicSensitivity"]))

    source_t, source_f, source_iso = fields(source_exif)
    reference_t, reference_f, reference_iso = fields(reference_exif)
    if min(source_t, source_f, source_iso, reference_t, reference_f, reference_iso) <= 0:
        raise ValueError("EXIF 中有非正数曝光参数")
    return (math.log2(reference_t / source_t) +
            2 * math.log2(source_f / reference_f) +
            math.log2(reference_iso / source_iso))


def evaluate(manifest: Path) -> dict:
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("manifest 必须是 JSON 数组")
    results = []
    for index, item in enumerate(records, 1):
        source = (manifest.parent / item["input"]).resolve()
        reference = (manifest.parent / item["reference"]).resolve()
        observation = item.get("observation") or describe_image(str(source), VISION_INSTRUCTIONS)
        source_info, reference_info = image_info(source), image_info(reference)
        if source_info["exif"].get("Model") != reference_info["exif"].get("Model"):
            raise ValueError(f"第 {index} 组不是同一机型")
        regions = parse_observation(observation)["regions"]
        metrics = analyze_histogram(source, regions)
        decision = assess_z30_jpeg(source_info, metrics, observation)
        if decision["ev"] is None:
            results.append({"case": index, "status": decision["status"], "error_ev": None})
            continue
        reference_delta = relative_jpeg_ev(source_info["exif"], reference_info["exif"])
        error = decision["ev"] - reference_delta
        results.append({"case": index, "status": decision["status"],
                        "suggested_ev": round(decision["ev"], 3),
                        "reference_ev": round(reference_delta, 3),
                        "error_ev": round(error, 3), "within_1_ev": abs(error) <= 1})
    scored = [entry for entry in results if entry["error_ev"] is not None]
    return {"cases": results, "scored": len(scored),
            "within_1_ev": sum(entry["within_1_ev"] for entry in scored),
            "unscored": len(results) - len(scored)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest), ensure_ascii=False, indent=2))
