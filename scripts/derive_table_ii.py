#!/usr/bin/env python3
"""Derive paper Table II from the committed per-model verification CSVs.

The paper's Table II has four outcome columns. For this table only, the
historical reporting rule groups the explicit TIMEOUT value and an empty
verdict cell into ERROR. All source verdict counts are retained in the JSON
output so the grouping is visible and auditable.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "verified"
MODEL_FILES = {
    "GPT-5": "github_gpt_5.csv",
    "Gemini 2.5 Flash": "gemini_gemini_2_5_flash.csv",
    "Codestral": "github_codestral_2501.csv",
    "DeepSeek R1": "github_deepseek_r1_0528.csv",
    "Grok 3": "github_grok_3.csv",
    "DeepSeek V3": "github_deepseek_v3_0324.csv",
    "GPT-4.1": "github_gpt_4_1.csv",
    "o4-mini": "github_o4_mini.csv",
    "o3": "github_o3.csv",
    "Gemini 2.5 Pro": "gemini_gemini_2_5_pro.csv",
    "Llama 3.1 405B": "github_meta_llama_3_1_405b_instruct.csv",
}
EXPECTED_ROWS_PER_MODEL = 250
PAPER_OUTCOMES = ("UNSAT", "SAT", "WARNING", "ERROR")


def read_verdict_counts(path: Path) -> tuple[Counter[str], Counter[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_ROWS_PER_MODEL:
        raise ValueError(
            f"{path.relative_to(ROOT)} has {len(rows)} rows; "
            f"expected {EXPECTED_ROWS_PER_MODEL}"
        )
    if not rows or "verdict" not in rows[0]:
        raise ValueError(f"{path.relative_to(ROOT)} has no verdict column")

    verdicts = [row.get("verdict", "").strip().upper() for row in rows]
    unexpected = sorted(set(verdicts) - {"UNSAT", "SAT", "WARNING", "ERROR", "TIMEOUT", ""})
    if unexpected:
        raise ValueError(f"{path.relative_to(ROOT)} has unexpected verdicts: {unexpected}")

    source_counts = Counter(verdicts)
    counts = source_counts.copy()
    # Explicit Table II reporting rule: TIMEOUT and empty verdict are counted
    # as ERROR. Keep the originals in the emitted source_verdict_counts.
    counts["ERROR"] += source_counts["TIMEOUT"] + source_counts[""]
    return source_counts, counts


def result() -> dict[str, object]:
    table: dict[str, object] = {}
    run_total = 0
    for model, filename in MODEL_FILES.items():
        path = DATA_DIR / filename
        source_counts, counts = read_verdict_counts(path)
        total = EXPECTED_ROWS_PER_MODEL
        run_total += total
        table[model] = {
            "source_verdict_counts": {
                key or "blank": source_counts[key]
                for key in ("UNSAT", "SAT", "WARNING", "ERROR", "TIMEOUT", "")
            },
            "table_ii_counts": {outcome: counts[outcome] for outcome in PAPER_OUTCOMES},
            "table_ii_percent": {
                outcome.lower(): round(counts[outcome] * 100.0 / total, 1)
                for outcome in PAPER_OUTCOMES
            },
        }

    expected_total = len(MODEL_FILES) * EXPECTED_ROWS_PER_MODEL
    if run_total != expected_total or run_total != 2750:
        raise ValueError(f"expected 2,750 total runs; derived {run_total}")

    return {
        "table": table,
        "model_count": len(MODEL_FILES),
        "runs_per_model": EXPECTED_ROWS_PER_MODEL,
        "total_runs": run_total,
        "aggregation_rule": (
            "For Table II, source verdict TIMEOUT and blank verdict are added to ERROR; "
            "the source counts remain present for inspection. Percentages use 250 rows "
            "per model and are rounded to one decimal place."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(result(), indent=2, sort_keys=False))
