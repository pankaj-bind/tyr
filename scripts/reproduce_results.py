#!/usr/bin/env python3
"""Recompute and compare all three committed result payloads in one command.

This prints the reproducible scientific content. `osaudit run` remains the
writer for each committed result because it adds and verifies provenance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from derive_current_category_counts import result as category_result  # noqa: E402
from derive_fallback_input_distribution import result as fallback_result  # noqa: E402
from derive_table_ii import result as table_ii_result  # noqa: E402


RESULTS = {
    "table_ii_verification_outcomes": (
        "results/table_ii_verification_outcomes.json",
        table_ii_result,
    ),
    "current_category_counts": (
        "results/current_category_counts.json",
        category_result,
    ),
    "fallback_input_distribution": (
        "results/fallback_input_distribution.json",
        fallback_result,
    ),
}


def main() -> int:
    recomputed: dict[str, object] = {}
    mismatches: list[str] = []
    for name, (relative_path, derive) in RESULTS.items():
        payload = derive()
        recomputed[name] = payload
        committed = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
        committed.pop("provenance", None)
        if payload != committed:
            mismatches.append(relative_path)

    if mismatches:
        print("Committed scientific payload differs from recomputation:", file=sys.stderr)
        for path in mismatches:
            print(f"- {path}", file=sys.stderr)
        return 1

    print(json.dumps(recomputed, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
