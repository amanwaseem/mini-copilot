"""Load .py files from the downloaded projects and split them into train / test.

The split is 70% training / 30% testing, measured in lines of code. It is done
by project, not by file, so the test set contains code from projects the models
never saw during training: projects are shuffled and moved into the test set
until it holds about 30% of all lines.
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
        l_tr = sum(_lines(s) for s in self.train_sources)
        l_te = sum(_lines(s) for s in self.test_sources)
        total = (l_tr + l_te) or 1
        return (f"train: {len(self.train)} projects, {n_tr} files, {l_tr} lines ({l_tr / total:.0%}) | "
                f"test: {len(self.test)} projects, {n_te} files, {l_te} lines ({l_te / total:.0%})\n"
                f"test projects: {', '.join(sorted(self.test))}")


def _lines(source: str) -> int:
    return source.count("\n") + 1


def python_files(project_dir: Path) -> list[str]:
    sources = []
    for path in sorted(project_dir.rglob("*.py")):
        # only folders inside the project count: a parent folder called `build` must not hide it
        if any(part in SKIP_DIRS for part in path.relative_to(project_dir).parts):
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            sources.append(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
    return sources


def split_projects(sizes: dict[str, int], test_fraction: float = 0.3, seed: int = 329) -> set[str]:
    """Names of the projects that go into the test set.

    Projects are shuffled, then added to the test set one at a time, choosing
    each time whether adding the next project brings the test share closer to
    `test_fraction` (measured in lines of code). At least one project is always
    held out, and at least one is always kept for training.
    """
    names = sorted(sizes)
    random.Random(seed).shuffle(names)
    total = sum(sizes.values()) or 1
    test: set[str] = set()
    test_lines = 0
    for name in names:
        if len(test) == len(names) - 1:
            break
        with_it = abs((test_lines + sizes[name]) / total - test_fraction)
        without = abs(test_lines / total - test_fraction)
        if not test or with_it < without:
            test.add(name)
            test_lines += sizes[name]
    return test


def load_dataset(raw_dir: Path = RAW_DIR, test_fraction: float = 0.3, seed: int = 329) -> Dataset:
    projects = sorted(p for p in raw_dir.iterdir() if p.is_dir()) if raw_dir.exists() else []
    if len(projects) < 2:
        raise FileNotFoundError(f"Need at least 2 projects in {raw_dir}. Run `python -m copilot.data.collect` first.")
    files = {proj.name: python_files(proj) for proj in projects}
    # a failed or partial clone has no usable code: leave it out of the split
    files = {name: srcs for name, srcs in files.items() if srcs}
    if len(files) < 2:
        raise ValueError(f"Need at least 2 projects with Python code in {raw_dir}, found {len(files)}.")
    sizes = {name: sum(_lines(s) for s in srcs) for name, srcs in files.items()}
    test = split_projects(sizes, test_fraction, seed)
    ds = Dataset()
    for name, srcs in files.items():
        (ds.test if name in test else ds.train)[name] = srcs
    return ds


if __name__ == "__main__":
    print(load_dataset().summary())
