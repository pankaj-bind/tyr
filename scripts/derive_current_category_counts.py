#!/usr/bin/env python3
"""Count categories in the current benchmark JSON without mapping Table I groups.

The published PDF's Table I uses an older, undocumented split. This result is
an inventory of the current source file only; it is not a reconstruction of
the published table and must not be cited as one.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "benchmarks" / "tyr_benchmark_250.json"


def result() -> dict[str, object]:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))
    counts = Counter(row["category"] for row in records)
    return {
        "record_count": len(records),
        "category_count": len(counts),
        "current_category_counts": dict(sorted(counts.items())),
        "scope": (
            "Current category inventory from data/benchmarks/tyr_benchmark_250.json. "
            "The PDF's Table I uses an older split; no mapping to its eight rows "
            "is asserted."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(result(), indent=2))
