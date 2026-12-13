"""Offline checks for benchmark downloads, label separation and scaling."""

import gzip
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from src.benchmarks import BENCHMARKS, CHECKSUMS, load_benchmark
from src.data import download_data, load_features


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_download_sipu_once_and_reject_corrupt_cache(self):
        files = {
            "a3.data.gz": gzip.compress(b"2 1\n6 1\n4 1\n"),
            "a3.labels0.gz": gzip.compress(b"2\n1\n2\n"),
        }
        hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
        with patch.dict(CHECKSUMS, hashes), patch.dict(BENCHMARKS, a3=(3, 2, 2)):
            with patch("src.benchmarks.urlopen", side_effect=[BytesIO(b) for b in files.values()]) as fetch:
                download_data(self.directory, iter(["a3"]))
                download_data(self.directory, ["a3"])
                self.assertEqual(fetch.call_count, 2)
            X, y, info = load_benchmark("a3", self.directory)
            np.testing.assert_array_equal(X, [[0, 0], [1, 0], [0.5, 0]])
            np.testing.assert_array_equal(y, [1, 0, 1])
            self.assertEqual(info["classes"], [1, 2])
            self.assertEqual([item["sha256"] for item in info["inputs"]], list(hashes.values()))
            np.testing.assert_array_equal(load_features("a3", self.directory)[0], X)
            (self.directory / "a3.labels0.gz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_benchmark("a3", self.directory)

    def test_bad_download_is_not_cached(self):
        with patch("src.benchmarks.urlopen", return_value=BytesIO(b"bad response")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_data(self.directory, ["optdigits"])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_uci_split_order_and_label_positions(self):
        cases = {
            "segmentation": {
                "segmentation.data": "header\n" * 5 + "SKY,2,4\nGRASS,4,2\n",
                "segmentation.test": "header\n" * 5 + "SKY,6,0\n",
            },
            "optdigits": {"optdigits.tra": "2,4,9\n4,2,0\n", "optdigits.tes": "6,0,9\n"},
        }
        for dataset, members in cases.items():
            with self.subTest(dataset=dataset):
                path = self.directory / f"{dataset}.zip"
                with ZipFile(path, "w") as archive:
                    for member, data in members.items():
                        archive.writestr(member, data)
                digest = sha256(path.read_bytes()).hexdigest()
                with patch.dict(CHECKSUMS, {path.name: digest}), patch.dict(BENCHMARKS, {dataset: (3, 2, 2)}):
                    X, y, _ = load_benchmark(dataset, self.directory)
                    np.testing.assert_array_equal(X, [[0, 1], [0.5, 0.5], [1, 0]])
                    np.testing.assert_array_equal(y, [1, 0, 1])

    def test_missing_data_and_unsupported_preprocessing(self):
        with self.assertRaisesRegex(FileNotFoundError, "--dataset unbalance"):
            load_benchmark("unbalance", self.directory)
        with self.assertRaisesRegex(ValueError, "paper datasets"):
            load_features("a1", self.directory, "author")
