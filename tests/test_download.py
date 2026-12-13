"""Regression check for an interrupted paper download."""

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data import _save_stream


class DownloadTest(unittest.TestCase):
    def test_short_read_keeps_existing_data_and_allows_retry(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.dat"
            path.write_bytes(b"original")
            with self.assertRaisesRegex(OSError, "Incomplete download"):
                _save_stream(BytesIO(b"half"), path, 8)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(path.parent.iterdir()), [path])
            _save_stream(BytesIO(b"complete"), path, 8)
            self.assertEqual(path.read_bytes(), b"complete")
