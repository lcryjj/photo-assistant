"""XMP 预设目录、明确选择、非覆盖式 JPEG 近似渲染。"""

import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from conversation import reply
from image_input import image_info
from photo_workflow import WorkflowState, edit_finished_photo
from preset_library import apply_preset, catalog, load_preset, resolve_preset
from preset_library.catalog import preset_root


SAMPLE_XMP = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
<rdf:RDF><rdf:Description rdf:about=""
 crs:Exposure2012="+1" crs:Contrast2012="+20"
 crs:SaturationAdjustmentRed="-30" crs:CameraProfile="Adobe Standard">
<crs:ToneCurvePV2012><rdf:Seq>
<rdf:li>0, 8</rdf:li><rdf:li>128, 142</rdf:li><rdf:li>255, 250</rdf:li>
</rdf:Seq></crs:ToneCurvePV2012>
</rdf:Description></rdf:RDF></x:xmpmeta>'''

SPLIT_ONLY_XMP = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
<rdf:RDF><rdf:Description rdf:about="" crs:SplitToningShadowHue="210"
 crs:SplitToningShadowSaturation="35" crs:SplitToningHighlightHue="45"
 crs:SplitToningHighlightSaturation="25"/></rdf:RDF></x:xmpmeta>'''


class PresetLibraryTests(unittest.TestCase):
    def test_default_library_is_inside_project(self):
        with patch.dict(os.environ, {}, clear=True):
            expected = Path(__file__).resolve().parents[1] / "preset_library" / "presets"
            self.assertEqual(preset_root(), expected)
            self.assertTrue(expected.is_dir())

    def test_library_path_can_be_overridden(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"PHOTO_PRESET_DIR": folder}):
                self.assertEqual(preset_root(), Path(folder).resolve())

    def make_library(self, folder: str) -> tuple[Path, Path]:
        root = Path(folder) / "presets"
        (root / "日系").mkdir(parents=True)
        (root / "电影").mkdir(parents=True)
        (root / "日系" / "清淡.xmp").write_text(SAMPLE_XMP, encoding="utf-8")
        (root / "电影" / "清淡.xmp").write_text(SAMPLE_XMP, encoding="utf-8")
        source = Path(folder) / "source.jpg"
        exif = Image.Exif()
        exif[272] = "NIKON Z 30"
        Image.new("RGB", (32, 24), (90, 120, 150)).save(source, quality=100, exif=exif)
        return root, source

    def test_catalog_requires_unambiguous_preset(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _ = self.make_library(folder)
            self.assertEqual(len(catalog(root)), 2)
            with self.assertRaisesRegex(ValueError, "匹配 2 个"):
                resolve_preset("清淡", root)
            entry = resolve_preset("日系/清淡", root)
            preset = load_preset(entry)
        self.assertEqual(preset.settings["Exposure2012"], "+1")
        self.assertEqual(len(preset.curves["ToneCurvePV2012"]), 3)

    def test_preset_changes_pixels_and_never_overwrites_source_or_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root, source = self.make_library(folder)
            preset = load_preset(resolve_preset("日系/清淡", root))
            original = source.read_bytes()
            result = apply_preset(source, preset)
            with Image.open(source) as before, Image.open(result.output) as after:
                self.assertGreater(after.getpixel((10, 10))[0], before.getpixel((10, 10))[0])
                self.assertEqual(after.getexif().get(272), "NIKON Z 30")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(image_info(result.output)["provenance"]["status"], "edited")
            self.assertTrue(any("曝光 +1 EV" in item for item in result.applied))
            self.assertIn("Adobe 相机配置文件/Look", result.not_reproduced)
            second = apply_preset(source, preset)
            self.assertNotEqual(result.output, second.output)
            with self.assertRaises(FileExistsError):
                apply_preset(source, preset, result.output)
            with self.assertRaises(ValueError):
                apply_preset(source, preset, source)

    def test_split_toning_only_preset_is_rendered(self):
        with tempfile.TemporaryDirectory() as folder:
            root, source = self.make_library(folder)
            (root / "电影" / "双色.xmp").write_text(SPLIT_ONLY_XMP, encoding="utf-8")
            preset = load_preset(resolve_preset("电影/双色", root))
            result = apply_preset(source, preset)
            with Image.open(source) as before, Image.open(result.output) as after:
                self.assertNotEqual(after.getpixel((10, 10)), before.getpixel((10, 10)))
            self.assertIn("分离色调", result.applied)

    def test_terminal_can_browse_and_choose_a_preset(self):
        with tempfile.TemporaryDirectory() as folder:
            root, source = self.make_library(folder)
            state = WorkflowState(goal="拍室内静物")
            with patch("conversation.catalog", return_value=catalog(root)), \
                 patch("conversation.edit_finished_photo",
                       return_value=(Path(folder) / "edited.jpg", "已应用")) as editor:
                listing, state = reply("/presets 日系", state)
                answer, state = reply(f'/edit "{source}" --preset "日系/清淡"', state)
        self.assertIn("日系/清淡", listing)
        self.assertIn("已应用", answer)
        self.assertEqual(editor.call_args.kwargs["preset_name"], "日系/清淡")

    def test_workflow_preset_branch_does_not_call_visual_or_text_api(self):
        with tempfile.TemporaryDirectory() as folder:
            root, source = self.make_library(folder)
            state = WorkflowState(goal="拍室内静物")
            with patch("photo_workflow.resolve_preset",
                       side_effect=lambda name: resolve_preset(name, root)), \
                 patch("photo_workflow.describe_image") as vision, \
                 patch("photo_workflow.ask_agent") as agent:
                output, notes = edit_finished_photo(str(source), state,
                                                     preset_name="日系/清淡")
            self.assertTrue(output.is_file())
        self.assertIn("已近似应用预设", notes)
        self.assertIn("未等价复现", notes)
        vision.assert_not_called()
        agent.assert_not_called()

    def test_full_terminal_preset_application_uses_local_library(self):
        with tempfile.TemporaryDirectory() as folder:
            root, source = self.make_library(folder)
            state = WorkflowState(goal="拍室内静物")
            with patch.dict(os.environ, {"PHOTO_PRESET_DIR": str(root)}), \
                 patch("photo_workflow.describe_image") as vision, \
                 patch("photo_workflow.ask_agent") as agent:
                listing, state = reply("/presets 日系", state)
                answer, state = reply(f'/edit "{source}" --preset "日系/清淡"', state)
            self.assertIn("日系/清淡", listing)
            self.assertIn("已另存修图文件", answer)
            self.assertIn("已近似应用预设", answer)
            self.assertEqual(len(list(Path(folder).glob("source_preset_*.jpg"))), 1)
            vision.assert_not_called()
            agent.assert_not_called()


if __name__ == "__main__":
    unittest.main()
