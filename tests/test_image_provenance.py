"""修正版重新读入：保留拍摄信息，阻止错误的重拍换算，允许继续提亮。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from conversation import reply
from tests.offline_dialogue import OfflineDialogueTestCase
from exposure_engine import assess_z30_jpeg
from image_input import image_info
from photo_editing import apply_edit
from photo_editing.editor import EditRecipe
from photo_workflow import WorkflowState, correct_exposure_photo


VISUAL = ("场景类型：室内\n画面基调：常规\n主体曝光：合适\n"
          "重要高光：无\n主体区域：100,100,900,900\n高光区域：无")


def save_photo(path, software=None):
    exif = Image.Exif()
    exif[272] = "NIKON Z 30"
    exif[33434] = (1, 125)
    exif[33437] = (63, 10)
    exif[34855] = 3200
    if software:
        exif[305] = software
    Image.new("RGB", (64, 48), (90, 90, 90)).save(path, exif=exif)


class ImageProvenanceTests(OfflineDialogueTestCase):
    def test_curve_output_stays_edited_after_rename_and_accepts_further_brightening(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.jpg"
            save_photo(source)
            original = source.read_bytes()
            state = WorkflowState(goal="拍室内宿舍", scene_path=str(source), scene_observation=VISUAL)
            output, _ = correct_exposure_photo(str(source), state, adjustment_ev=0.5)
            renamed = output.with_name("renamed.jpg")
            output.rename(renamed)
            info = image_info(renamed)
            self.assertEqual(info["provenance"]["status"], "edited")
            self.assertEqual(info["exif"]["ExposureTime"], image_info(source)["exif"]["ExposureTime"])
            fresh = WorkflowState(goal="拍室内宿舍", topic="exposure")
            with patch("photo_workflow.describe_image", return_value=VISUAL):
                answer, fresh = reply(f"/scene {renamed}", fresh)
                params, fresh = reply("这张照片的参数是多少", fresh)
                brighter, fresh = reply("再调亮一点", fresh)
            self.assertEqual(fresh.exposure_decision["status"], "edited")
            self.assertIn("保留的原始拍摄参数", answer)
            self.assertNotIn("下一张先增加", answer)
            self.assertIn("不能代表修图后的亮度", params)
            self.assertIn("已另存更亮的版本", brighter)
            self.assertTrue(Path(fresh.last_exposure_output).is_file())
            self.assertEqual(source.read_bytes(), original)

    def test_basic_editor_also_marks_its_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.jpg"
            save_photo(source)
            output = apply_edit(source, EditRecipe(exposure_ev=0.2))
            self.assertEqual(image_info(source)["provenance"]["status"], "unknown")
            self.assertEqual(image_info(output)["provenance"]["status"], "edited")

    def test_legacy_curve_record_detected_without_software_tag(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "legacy.jpg"
            save_photo(source)
            source.with_suffix(".curve.json").write_text(json.dumps({
                "type": "auto_exposure_luminance_curve", "output": str(source)
            }), encoding="utf-8")
            info = image_info(source)
            self.assertEqual(info["provenance"]["status"], "edited")
            decision = assess_z30_jpeg(info, {}, "")
            self.assertEqual(decision["status"], "edited")
            self.assertIsNone(decision["ev"])

    def test_external_editing_tag_and_unmarked_file_are_distinguished(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.jpg"
            save_photo(path, "Adobe Photoshop Lightroom")
            self.assertEqual(image_info(path)["provenance"]["status"], "edited")
            save_photo(path, "Ver.1.00")
            self.assertEqual(image_info(path)["provenance"]["status"], "unknown")
            path.with_suffix(".curve.json").write_text("{broken json", encoding="utf-8")
            self.assertEqual(image_info(path)["provenance"]["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
