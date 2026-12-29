import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import process_images as mod

class OfflineTests(unittest.TestCase):
    def test_title_and_collision(self):
        self.assertEqual(mod.safe_title(" Scene 1?! "), "Scene1")
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            (root / "scene.jpg").write_bytes(b"fixture")
            self.assertEqual(mod.unique_path(root, "scene", ".jpg").name, "scene_1.jpg")

    def test_mock_pipeline_preview_and_copy(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            src = root / "fixture.jpg"
            src.write_bytes(b"synthetic")
            output = root / "output"
            cfg = SimpleNamespace(conf_threshold=0.5, labels_on_miss=False,
                gemini_cmd="never-run-real-cli", dry_run=True, copy_to=output)
            with patch.object(mod, "vision_analyze_sync",
                return_value=mod.VisionResult(None,0.0,["synthetic"])), \
                patch.object(mod, "run_gemini_cli", new=AsyncMock(return_value=("scene","模拟描述"))):
                preview = asyncio.run(mod.process_one(src, None, cfg))
                self.assertEqual(preview["caption"], "模拟描述")
                self.assertFalse(output.exists())
                cfg.dry_run = False
                asyncio.run(mod.process_one(src, None, cfg))
                self.assertEqual((output / "scene.jpg").read_bytes(), b"synthetic")
                self.assertTrue(src.exists())

if __name__ == "__main__":
    unittest.main()
