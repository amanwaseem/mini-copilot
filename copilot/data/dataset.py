"""Load .py files from the downloaded projects and split them into train / test.

The split is by project, not by file, so the test set contains code from
projects the models never saw during training.
"""

import random
from dataclasses import dataclass, field
from pathlib import Path

from .collect import RAW_DIR

SKIP_DIRS = {".git", "venv", ".venv", "build", "dist", "__pycache__", "node_modules", "site-packages"}
MAX_FILE_BYTES = 200_000  # skip huge generated files


@dataclass
class Dataset:
    train: dict[str, list[str]] = field(default_factory=dict)  # project -> file sources
    test: dict[str, list[str]] = field(default_factory=dict)

    @property
    def train_sources(self) -> list[str]:
        return [s for files in self.train.values() for s in files]

    @property
    def test_sources(self) -> list[str]:
        return [s for files in self.test.values() for s in files]

    def summary(self) -> str:
        n_tr, n_te = len(self.train_sources), len(self.test_sources)
        return (f"train: {len(self.train)} projects, {n_tr} files | "
                f"test: {len(self.test)} projects, {n_te} files")


def python_files(project_dir: Path) -> list[str]:
    sources = []
    for path in sorted(project_dir.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            sources.append(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
    return sources


def load_dataset(raw_dir: Path = RAW_DIR, test_fraction: float = 0.2, seed: int = 329) -> Dataset:
    projects = sorted(p for p in raw_dir.iterdir() if p.is_dir()) if raw_dir.exists() else []
    if not projects:
        raise FileNotFoundError(f"No projects in {raw_dir}. Run `python -m copilot.data.collect` first.")
    rng = random.Random(seed)
    rng.shuffle(projects)
    n_test = max(1, round(len(projects) * test_fraction))
    ds = Dataset()
    for i, proj in enumerate(projects):
        target = ds.test if i < n_test else ds.train
        target[proj.name] = python_files(proj)
    return ds


if __name__ == "__main__":
    print(load_dataset().summary())
