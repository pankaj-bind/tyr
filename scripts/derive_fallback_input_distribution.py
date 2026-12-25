#!/usr/bin/env python3
"""Summarize fallback input counts recorded in the committed verified CSVs.

This reports the counts present in historical `error_detail` cells, separately
from the current fallback generator's arity-dependent behavior. It does not
claim that all fallback runs use one fixed input count.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "data" / "verified"
MODEL_FILES = {
    "gemini_gemini_2_5_flash": "gemini_gemini_2_5_flash.csv",
    "gemini_gemini_2_5_pro": "gemini_gemini_2_5_pro.csv",
    "github_codestral_2501": "github_codestral_2501.csv",
    "github_deepseek_r1_0528": "github_deepseek_r1_0528.csv",
    "github_deepseek_v3_0324": "github_deepseek_v3_0324.csv",
    "github_gpt_4_1": "github_gpt_4_1.csv",
    "github_gpt_5": "github_gpt_5.csv",
    "github_grok_3": "github_grok_3.csv",
    "github_meta_llama_3_1_405b_instruct": "github_meta_llama_3_1_405b_instruct.csv",
    "github_o3": "github_o3.csv",
    "github_o4_mini": "github_o4_mini.csv",
}
EXPECTED_ROWS_PER_MODEL = 250
FALLBACK_INPUTS = re.compile(
    r"\b(?:across|in)\s+(\d+)\s+(?:test\s+)?(?:inputs?|tests?)\b",
    re.IGNORECASE,
)


def current_generator_counts() -> dict[str, int]:
    """Measure the current committed generator for representative arities."""
    sys.path.insert(0, str(ROOT / "backend"))
    from verifier.concrete_fallback import generate_test_inputs

    return {
        "one_scalar_parameter": len(generate_test_inputs(["x"], {"x": "scalar"})),
        "one_list_parameter": len(generate_test_inputs(["x"], {"x": "list"})),
        "two_scalar_parameters": len(
            generate_test_inputs(["x", "y"], {"x": "scalar", "y": "scalar"})
        ),
        "three_scalar_parameters": len(
            generate_test_inputs(
                ["x", "y", "z"], {"x": "scalar", "y": "scalar", "z": "scalar"}
            )
        ),
    }


def result() -> dict[str, object]:
    counts: Counter[int] = Counter()
    by_model: dict[str, Counter[int]] = defaultdict(Counter)
    row_counts: dict[str, int] = {}

    for model, filename in MODEL_FILES.items():
        path = CSV_DIR / filename
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != EXPECTED_ROWS_PER_MODEL:
            raise ValueError(
                f"{path.relative_to(ROOT)} has {len(rows)} rows; "
                f"expected {EXPECTED_ROWS_PER_MODEL}"
            )
        row_counts[model] = len(rows)
        for row in rows:
            detail = row.get("error_detail", "")
            if "concrete" not in detail.casefold():
                continue
            matches = FALLBACK_INPUTS.findall(detail)
            if len(matches) > 1:
                raise ValueError(
                    f"multiple fallback input counts in {filename}:{row.get('id', '?')}"
                )
            if matches:
                n = int(matches[0])
                counts[n] += 1
                by_model[model][n] += 1

    total_rows = sum(row_counts.values())
    return {
        "source_rows": total_rows,
        "fallback_records_with_recorded_input_count": sum(counts.values()),
        "recorded_input_count_distribution": {
            str(n): counts[n] for n in sorted(counts)
        },
        "recorded_input_count_by_model": {
            model: {str(n): per_model[n] for n in sorted(per_model)}
            for model, per_model in sorted(by_model.items())
        },
        "current_generator_input_counts": current_generator_counts(),
        "interpretation": (
            "Historical CSV error_detail records show multiple fallback sizes. "
            "The current generator returns a type-pool-sized set for one parameter, "
            "20x20 inputs for two parameters, and 500 random tuples for three or more."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(result(), indent=2))
