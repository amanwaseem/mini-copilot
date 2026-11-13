"""Download the open-source Python projects that make up the dataset.

Usage:
    python -m copilot.data.collect                 # clone every repo in data/repos.txt
    python -m copilot.data.collect --search 15     # also find extra repos via the GitHub REST API

Repos are shallow-cloned into data/raw/<owner>__<repo>/ (ignored by git).
The exact commit, file count and line count of every project are recorded in
data/sources.csv so the dataset can be documented and rebuilt.
"""

import argparse
import csv
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_LIST = ROOT / "data" / "repos.txt"
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"


def read_repo_list(path: Path = REPO_LIST) -> list[str]:
    lines = path.read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def search_github(count: int, min_stars: int = 1000) -> list[str]:
    """Find popular pure-Python repos with the GitHub search API."""
    import requests

    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(
        "https://api.github.com/search/repositories",
        params={"q": f"language:python stars:>{min_stars}", "sort": "stars", "per_page": count},
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    return [item["full_name"] for item in resp.json()["items"]]


def clone(full_name: str, dest_root: Path = RAW_DIR) -> Path:
    dest = dest_root / full_name.replace("/", "__")
    if dest.exists():
        print(f"  already have {full_name}")
        return dest
    dest_root.mkdir(parents=True, exist_ok=True)
    print(f"  cloning {full_name}")
    subprocess.run(
        ["git", "clone", "--depth", "1", f"https://github.com/{full_name}.git", str(dest)],
        check=True,
    )
    return dest


def write_sources(repos: list[str], raw_dir: Path = RAW_DIR, out: Path = SOURCES_CSV) -> None:
    """Record where every project came from (URL and exact commit) and its size."""
    rows = []
    for name in repos:
        dest = raw_dir / name.replace("/", "__")
        if not dest.exists():
            continue
        commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        py_files = [p for p in dest.rglob("*.py") if ".git" not in p.parts]
        lines = 0
        for p in py_files:
            try:
                lines += p.read_text(encoding="utf-8").count("\n") + 1
            except (UnicodeDecodeError, OSError):
                pass
        rows.append({"project": name, "url": f"https://github.com/{name}", "commit": commit,
                     "py_files": len(py_files), "py_lines": lines})
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["project", "url", "commit", "py_files", "py_lines"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", type=int, default=0, help="number of extra repos to find via the GitHub API")
    args = parser.parse_args()

    repos = read_repo_list()
    if args.search:
        repos += [r for r in search_github(args.search) if r not in repos]
    print(f"Collecting {len(repos)} repositories")
    for name in repos:
        try:
            clone(name)
        except subprocess.CalledProcessError as exc:
            print(f"  failed: {name} ({exc})")
    write_sources(repos)


if __name__ == "__main__":
    main()
