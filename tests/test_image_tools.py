"""图像输入、直方图和实际像素处理的独立验证。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from histogram import analyze_histogram
from image_input import image_data_url, image_info
from image_input.vision import describe_image
from photo_editing import EditRecipe, apply_edit


class ImageToolsTests(unittest.TestCase):
    def test_mpo_labeled_jpg_reads_main_image_pixels_and_exif(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nikon.JPG"
            exif = Image.Exif()
            exif[272] = "NIKON Z 30"
            Image.new("RGB", (8, 6), (90, 100, 110)).save(path, exif=exif)
            original_open = Image.open

            def report_mpo(source):
                image = original_open(source)
                image.format = "MPO"
                return image

            with patch("image_input.reader.Image.open", side_effect=report_mpo):
                info = image_info(path)
                metrics = analyze_histogram(path)
                preview = image_data_url(path)
        self.assertEqual(info["format"], "MPO")
        self.assertEqual(info["exif"]["Model"], "NIKON Z 30")
        self.assertEqual(metrics["pixels"], 48)
        self.assertTrue(preview.startswith("data:image/jpeg;base64,"))

    def test_histogram_comes_from_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            image = Image.new("RGB", (2, 1))
            image.putdata([(0, 0, 0), (255, 255, 255)])
            image.save(path)
            result = analyze_histogram(path)
            self.assertEqual(result["pixels"], 2)
            self.assertEqual(result["histograms"]["luminance"][0], 1)
            self.assertEqual(result["histograms"]["luminance"][255], 1)
            self.assertEqual(result["near_white_percent"], 50.0)
            self.assertEqual(image_info(path)["width"], 2)
            self.assertTrue(image_data_url(path).startswith("data:image/jpeg;base64,"))

    def test_edit_never_overwrites_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.png"
            Image.new("RGB", (2, 2), (100, 100, 100)).save(source)
            result = apply_edit(source, EditRecipe(exposure_ev=1))
            with Image.open(result) as edited:
                self.assertGreater(edited.getpixel((0, 0))[0], 100)
            second = apply_edit(source, EditRecipe(exposure_ev=1))
            self.assertNotEqual(result, second)
            with self.assertRaises(FileExistsError):
                apply_edit(source, EditRecipe(exposure_ev=1), result)
            with self.assertRaises(ValueError):
                apply_edit(source, EditRecipe(), source)

    def test_visual_request_contains_actual_image(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scene.png"
            Image.new("RGB", (2, 2), (100, 120, 140)).save(source)
            client = Mock()
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="侧光"))]
            )
            self.assertEqual(describe_image(str(source), "看光线", client=client), "侧光")
            call = client.chat.completions.create.call_args
            content = call.kwargs["messages"][1]["content"]
            self.assertEqual(content[0]["text"], "看光线")
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
