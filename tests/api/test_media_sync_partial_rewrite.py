"""Media already on the worker is rewritten into its prompt even when the sync runs out of time.

queue_orchestration cancels sync_worker_media at media_sync_timeout_seconds and
dispatches anyway. Files the worker was found to have (or that finished
uploading) must still point at their worker-local paths; otherwise an
"[output]" image the worker holds under input/distributed-media/ is looked up
in the worker's own output folder.
"""
import asyncio
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import test_media_sync as media_sync_tests


class PartialSyncRewriteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ms = media_sync_tests._load_media_sync_module()
        self.tmp = tempfile.TemporaryDirectory(prefix="media-partial-")
        root = Path(self.tmp.name)
        for name in ("input", "output", "temp"):
            (root / name).mkdir()
        (root / "output" / "a.png").write_bytes(b"\x89PNG first")
        (root / "input" / "big.mp4").write_bytes(b"\x00" * 1024)

        def annotated(name):
            base, _, annotation = name.partition(" [")
            folder = {"output]": "output", "temp]": "temp"}.get(annotation, "input")
            return str(root / folder / base)

        self.modules_patch = patch.dict(sys.modules, {"folder_paths": types.SimpleNamespace(
            get_annotated_filepath=annotated,
            get_input_directory=lambda: str(root / "input"),
            get_output_directory=lambda: str(root / "output"),
            get_temp_directory=lambda: str(root / "temp"),
        )})
        self.modules_patch.start()
        self.ms._hash_cache.clear()
        self.root = root

    async def asyncTearDown(self):
        self.modules_patch.stop()
        self.ms._hash_cache.clear()
        self.tmp.cleanup()

    async def test_found_media_is_rewritten_when_a_later_upload_times_out(self):
        async def worker_has(worker, normalized, file_hash, *args, **kwargs):
            return normalized.endswith("a.png")  # the worker already holds the output image

        uploading = asyncio.Event()

        async def slow_upload(*args, **kwargs):
            uploading.set()
            await asyncio.sleep(30)  # a large video over a slow link
            return True, "big.mp4"

        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png [output]"}},
            "2": {"class_type": "LoadVideo", "inputs": {"file": "big.mp4"}},
        }
        with patch.object(self.ms, "_worker_has_media", worker_has), \
                patch.object(self.ms, "_upload_media_to_worker", slow_upload):
            sync = asyncio.ensure_future(self.ms.sync_worker_media({"id": "w"}, prompt, budget_seconds=30))
            await asyncio.wait_for(uploading.wait(), 30)
            sync.cancel()  # what the caller's wait_for() does when its time is up
            with self.assertRaises(asyncio.CancelledError):
                await sync

        file_hash = self.ms._md5_file_cached(str(self.root / "output" / "a.png"))
        expected = self.ms._worker_media_target("a.png [output]", file_hash)
        self.assertEqual(prompt["1"]["inputs"]["image"], expected)
        self.assertEqual(prompt["2"]["inputs"]["file"], "big.mp4")  # never confirmed: left as is


if __name__ == "__main__":
    unittest.main()
