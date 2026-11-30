import pytest

from copilot.data.dataset import load_dataset, python_files, split_projects

SIZES = {"tiny": 10, "small": 500, "medium": 2_000, "big": 8_000, "huge": 20_000, "mid2": 3_000}


def test_split_is_deterministic_for_a_seed():
    assert split_projects(SIZES, 0.3, seed=1) == split_projects(SIZES, 0.3, seed=1)


@pytest.mark.parametrize("seed", range(20))
def test_split_keeps_both_sides_non_empty(seed):
    test = split_projects(SIZES, 0.3, seed)
    assert test and test < set(SIZES)


def test_split_with_two_projects():
    test = split_projects({"a": 1, "b": 1}, test_fraction=0.99)
    assert len(test) == 1


def _make_project(root, name, n_files, lines_per_file):
    proj = root / name
    (proj / "pkg").mkdir(parents=True)
    for i in range(n_files):
        (proj / "pkg" / f"m{i}.py").write_text("x = 1\n" * lines_per_file)
    # files under skipped folders must be ignored
    (proj / "venv").mkdir()
    (proj / "venv" / "ignored.py").write_text("y = 2\n" * 1000)
    return proj


def test_python_files_skips_venv(tmp_path):
    proj = _make_project(tmp_path, "p", n_files=2, lines_per_file=3)
    assert len(python_files(proj)) == 2


def test_python_files_only_skips_folders_inside_the_project(tmp_path):
    # a parent folder called "build" must not hide the whole project
    proj = _make_project(tmp_path / "build", "p", n_files=1, lines_per_file=2)
    assert len(python_files(proj)) == 1


def test_load_dataset_splits_by_project(tmp_path):
    for i, size in enumerate([5, 10, 20, 40, 80]):
        _make_project(tmp_path, f"proj{i}", n_files=2, lines_per_file=size)
    ds = load_dataset(tmp_path, test_fraction=0.3, seed=3)
    assert set(ds.train) | set(ds.test) == {f"proj{i}" for i in range(5)}
    assert not set(ds.train) & set(ds.test)
    assert ds.train_sources and ds.test_sources
    assert "test projects:" in ds.summary()


@pytest.mark.parametrize("seed", range(10))
def test_load_dataset_ignores_projects_without_code(tmp_path, seed):
    _make_project(tmp_path, "real1", n_files=1, lines_per_file=50)
    _make_project(tmp_path, "real2", n_files=1, lines_per_file=50)
    (tmp_path / "broken").mkdir()                          # failed clone
    (tmp_path / "docs_only" / "venv").mkdir(parents=True)  # only skipped folders
    (tmp_path / "docs_only" / "venv" / "x.py").write_text("x = 1\n")
    ds = load_dataset(tmp_path, seed=seed)
    assert set(ds.train) | set(ds.test) == {"real1", "real2"}
    assert ds.train_sources and ds.test_sources


def test_load_dataset_needs_two_projects_with_code(tmp_path):
    _make_project(tmp_path, "only", n_files=1, lines_per_file=5)
    (tmp_path / "broken").mkdir()
    with pytest.raises(ValueError, match="at least 2 projects"):
        load_dataset(tmp_path)


def test_load_dataset_without_projects(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)
