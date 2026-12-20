"""Prepara uma divisão determinística a partir de uma exportação YOLO."""

import random
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import Path as ZipPath, ZipFile

import yaml


def prepare(archive: Path, output: Path, seed: int = 42) -> Path:
    if output.exists():
        raise FileExistsError(f"{output} já existe. Escolha outro caminho com --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, TemporaryDirectory(dir=output.parent) as tmp:
        source = archive if archive.is_dir() else ZipPath(stack.enter_context(ZipFile(archive)))
        root = Path(tmp)
        classes = [
            line.strip()
            for line in (source / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        images = sorted(
            Path("images") / item.name for item in (source / "images").iterdir()
            if item.is_file() and Path(item.name).suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not classes or len(images) < 10:
            raise ValueError("Informe classes e ao menos 10 imagens para a divisão.")
        if len({image.stem for image in images}) != len(images):
            raise ValueError("Existem imagens com o mesmo nome base.")

        random.Random(seed).shuffle(images)
        a = int(len(images) * 0.8)
        b = a + int(len(images) * 0.1)
        groups = {"train": images[:a], "val": images[a:b], "test": images[b:]}
        config = {"path": str(output.resolve()), "names": classes}
        for split, items in groups.items():
            config[split] = f"{split}/images"
            for image in items:
                for entry in (image, Path("labels") / f"{image.stem}.txt"):
                    target = root / split / entry
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with (source / entry.as_posix()).open("rb") as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            print(f"{split}: {len(items)} imagens")
        (root / "dataset.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True), encoding="utf-8"
        )
        root.rename(output)
    return output / "dataset.yaml"
