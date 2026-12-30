# Open-science audit notes

This repository contains the published IEEE-CICON 2026 paper, IEEE Xplore
11822309, as `paper.pdf`. Do not silently modify that published record. Any
paper correction requires co-author review and a separate decision about a
preprint or artifact version.

## Evidence and conflicts

- **Table I, PDF page 3:** the published eight-row split reports totals
  `25, 40, 30, 25, 30, 50, 40, 10` and Easy/Medium/Hard subtotals. The current
  benchmark JSON has 18 category labels. No source file or script in this repo
  establishes the historical mapping. `results/current_category_counts.json`
  is a diagnostic inventory of the current labels only; it is not Table I
  provenance. Do not infer an 18-to-8 mapping. The old table needs its original
  aggregation artifact or co-author review before any preprint-only correction.
- **Fallback size, PDF pages 2, 3, and 5:** the paper depicts/describes a fixed
  400-input fallback. Verified CSV `error_detail` observations record 24, 400,
  and 500 inputs at different frequencies. Current code behavior also depends
  on arity. The typed fallback JSON distinguishes historical observations from
  current code-path counts. A value of 400 in those records does not establish
  that every fallback run uses 400. `osaudit` may match a printed 400 to a
  numeric result with the same value; that direct match is not semantic proof
  of the paper's universal wording.
- **Counterexample, PDF page 2:** the paper says `target = -3`. A current rerun
  of the committed case produced `target = -7497`. The repository does not
  contain the original solver log that would establish the published witness.
- **Runtime, PDF pages 4–5:** `5,981 ms`, an average of `2.5 s`, and three
  13-second timing statements have no committed fallback-stage timing logs.
  The verified CSVs do contain `verify_latency_ms`, but
  `src/evaluators/verify_llm_results.py` measures the whole `verify_pair` call;
  it does not isolate fallback duration. Those values cannot be substituted
  for the paper's fallback-specific average, maximum, or screenshot timing.
  Bibliography citation `[13]` is nonempirical and is separate from the three
  timing-number findings.
- **Repository link, PDF page 1:** the published PDF does not prominently show
  the repository URL there. The repository is cited in the references on page
  6. A page-1 link belongs in a co-author-reviewed preprint/artifact revision.
- **Quote detector, PDF page 6:** `osaudit quotes` reports
  `“Bounded model checking to Algorithms, 3rd ed. MIT Press, ...”`. This is a
  bibliography line-join detection, not a source-verified quotation. No
  `[[quotes]]` entry is supplied because the joined text has not been verified
  as a quotation. The CLI has no quote-exclusion option.

## Reproduction and audit scope

Run `python scripts/reproduce_results.py` to recompute the three scientific
result payloads and compare them with committed JSON after removing only the
provenance block for comparison. The command prints the recomputed payloads; it
does not rewrite provenance. Each committed result's provenance is produced by
its `osaudit run` command documented in `README.md`.

`osaudit coverage --json` reports the machine-readable document, result, claim,
and masked-region inventory. Its numeric result matches do not resolve the
semantic conflicts listed above. No empirical claim is allowlisted in this
note.
