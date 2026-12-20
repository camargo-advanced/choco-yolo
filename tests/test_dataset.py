import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

from choco_yolo.dataset import prepare


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "data.zip"
        self.output = self.root / "dataset"
        with ZipFile(self.archive, "w") as source:
            source.writestr("classes.txt", "Cacau\n")
            for i in range(10):
                source.writestr(f"images/{i}.JPEG", b"image")
                source.writestr(f"labels/{i}.txt", "0 0.5 0.5 0.4 0.4")

    def test_split(self):
        config = yaml.safe_load(prepare(self.archive, self.output).read_text())
        self.assertEqual(config["names"], ["Cacau"])
        other = self.root / "repeat"
        prepare(self.archive, other)
        seen = set()
        for group, count in [("train", 8), ("val", 1), ("test", 1)]:
            files = {p.stem for p in (self.output / config[group]).iterdir()}
            self.assertEqual(len(files), count)
            self.assertEqual(files, {p.stem for p in (other / config[group]).iterdir()})
            self.assertEqual(files, {p.stem for p in (self.output / group / "labels").iterdir()})
            seen.update(files)
        self.assertEqual(len(seen), 10)

    def test_directory(self):
        source = self.root / "source"
        with ZipFile(self.archive) as archive:
            archive.extractall(source)
        prepare(source, self.output)
        self.assertEqual(len(list(self.output.glob("*/images/*.JPEG"))), 10)

    def test_missing_label(self):
        with ZipFile(self.archive, "a") as source:
            source.writestr("images/extra.png", b"image")
        with self.assertRaises((FileNotFoundError, KeyError)):
            prepare(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_existing_output(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare(self.archive, self.output)
