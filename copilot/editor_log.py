"""Log what happens to the editor's suggestions, to document the coding experience.

Each suggestion the editor shows is logged as `shown`, then either `accepted`
(Tab) or `dismissed` (Esc, or typing over it). The summary gives the
acceptance rate per model, so the experience with two models can be compared.

Usage:
    python -m copilot.editor --log results/editor_log.csv   # record a session
    python -m copilot.editor_log results/editor_log.csv     # summarize it
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

FIELDS = ["time", "model", "n", "event", "suggestion"]
EVENTS = ("shown", "accepted", "dismissed")


class SuggestionLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)

    def record(self, model: str, n: int, event: str, suggestion: str) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}, expected one of {EVENTS}")
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                    model, n, event, suggestion])


def summarize(path: str | Path) -> list[dict]:
    """Counts and acceptance rate per (model, n), in order of first appearance."""
    stats: dict[tuple[str, int], dict] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["model"], int(row["n"]))
            s = stats.setdefault(key, {"model": key[0], "n": key[1],
                                       **{e: 0 for e in EVENTS}})
            if row["event"] in EVENTS:
                s[row["event"]] += 1
    for s in stats.values():
        s["acceptance_rate"] = s["accepted"] / s["shown"] if s["shown"] else 0.0
    return list(stats.values())


def format_summary(rows: list[dict]) -> str:
    """Markdown table, ready to paste into docs/coding_experience.md."""
    lines = ["| Model | n | Shown | Accepted | Dismissed | Acceptance rate |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['n']} | {r['shown']} | {r['accepted']} | "
                     f"{r['dismissed']} | {r['acceptance_rate']:.0%} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(format_summary(summarize(args.log)))


if __name__ == "__main__":
    main()
