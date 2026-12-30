<p align="center">
  <h1 align="center">Tyr</h1>
  <p align="center">
    <strong>An Automated Formal Verification Tool for LLM-Generated Asymptotic Code Optimizations</strong>
  </p>
  <p align="center">
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white" alt="Python 3.12+"></a>
    <a href="https://github.com/Z3Prover/z3"><img src="https://img.shields.io/badge/Z3_Solver-4.13-blue?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCI+PHRleHQgeD0iNCIgeT0iMTgiIGZvbnQtc2l6ZT0iMTYiIGZpbGw9IndoaXRlIj7iiIA8L3RleHQ+PC9zdmc+" alt="Z3 Solver"></a>
    <a href="https://marketplace.visualstudio.com/"><img src="https://img.shields.io/badge/VS_Code-Extension-007ACC?logo=visualstudiocode&logoColor=white" alt="VS Code Extension"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  </p>
</p>

---

> **When an LLM says it "optimized" your code, did it preserve correctness?**
>
> Tyr answers that question with mathematical proof. It combines Bounded Model Checking via the Z3 theorem prover with a concrete execution fallback to catch semantic hallucinations in LLM-generated code -- before they reach production.

## Key Findings

**2,750 experiments** (11 frontier models x 250 problems)

**Table: Formal Verification Outcomes by Frontier Model (% of total benchmark runs)**

| Model | UNSAT (%) | SAT (%) | WARNING (%) | ERROR (%) |
| :--- | :--- | :--- | :--- | :--- |
| GPT-5 | 22.4 | 10.4 | 38.8 | 28.4 |
| Gemini 2.5 Flash | 22.0 | 16.4 | 25.6 | 36.0 |
| Codestral | 22.4 | 23.2 | 24.8 | 29.6 |
| DeepSeek R1 | 20.4 | 16.8 | 32.4 | 30.4 |
| Grok 3 | 19.6 | 26.8 | 28.8 | 24.8 |
| DeepSeek V3 | 18.8 | 21.2 | 30.0 | 30.0 |
| GPT-4.1 | 14.0 | 18.4 | 30.8 | 36.8 |
| o4-mini | 14.8 | 20.8 | 32.4 | 32.0 |
| o3 | 14.8 | 18.8 | 31.6 | 34.8 |
| Gemini 2.5 Pro | 16.8 | 14.8 | 26.0 | 42.4 |
| Llama 3.1 405B | 16.4 | 35.2 | 22.4 | 26.0 |

Even GPT-5, the best-performing model, still produced semantically incorrect "optimizations"

Table II is reproduced from the 11 committed verified CSV files by
`scripts/derive_table_ii.py`. The reported ERROR column includes source rows
whose verdict is `ERROR`, `TIMEOUT`, or blank; the JSON result retains each
source count separately. Regenerate the provenance-bearing result from the
repository root with:

```bash
osaudit run \
  --input data/verified/github_gpt_5.csv \
  --input data/verified/gemini_gemini_2_5_flash.csv \
  --input data/verified/github_codestral_2501.csv \
  --input data/verified/github_deepseek_r1_0528.csv \
  --input data/verified/github_grok_3.csv \
  --input data/verified/github_deepseek_v3_0324.csv \
  --input data/verified/github_gpt_4_1.csv \
  --input data/verified/github_o4_mini.csv \
  --input data/verified/github_o3.csv \
  --input data/verified/gemini_gemini_2_5_pro.csv \
  --input data/verified/github_meta_llama_3_1_405b_instruct.csv \
  -o results/table_ii_verification_outcomes.json -- \
  python scripts/derive_table_ii.py
```

The paper PDF's Table I category split has no matching derivation in this
repository. `scripts/derive_current_category_counts.py` inventories the 18
categories in the current benchmark JSON and writes
`results/current_category_counts.json`; it does not reconstruct the PDF's
older eight-row split. Reproduce it with:

```bash
osaudit run --input data/benchmarks/tyr_benchmark_250.json \
  -o results/current_category_counts.json -- \
  python scripts/derive_current_category_counts.py
```

The fallback-count distribution is reproduced from the verified CSVs'
`error_detail` fields in `results/fallback_input_distribution.json`: 763 records
report 24 inputs, 314 report 400, and 29 report 500. Typed observations are
listed separately from the current fallback generator's arity-specific counts;
see `schemas/fallback-input-distribution-v1.schema.json`. These measurements do
not establish a universal fixed-400-input behavior. Reproduce and compare all
three committed scientific result payloads in one command with:

```bash
python scripts/reproduce_results.py
```

That command prints the recomputed content and checks it against the committed
result payloads. It does not rewrite provenance. To regenerate a provenance
block, use the corresponding `osaudit run` command below for that result file.
For fallback distribution specifically:

```bash
osaudit run --input data/verified -o results/fallback_input_distribution.json -- \
  python scripts/derive_fallback_input_distribution.py
```

The verified CSVs include per-row `verify_latency_ms` for the complete
`verify_pair` call, not isolated fallback-stage duration. They therefore do
not reproduce the paper's fallback-only average/maximum or its `5,981 ms`
figure measurement. The remaining paper conflicts and missing evidence are recorded in
[`docs/OPEN_SCIENCE_AUDIT.md`](docs/OPEN_SCIENCE_AUDIT.md). The local PDF is the
published IEEE-CICON 2026 record. Its claims must not be silently changed; any
correction belongs in a co-author-reviewed preprint or artifact revision.

## How It Works

**Stage 1 -- Symbolic Verification (Z3 BMC):**
The original and LLM-generated functions are translated into Z3 constraints via AST-level symbolic execution. Z3 searches for any input within the bounded domain (arrays up to 5 elements, integers in bounded ranges) where the two functions produce different outputs.

**Stage 2 -- Concrete Fallback:**
When Z3 returns `UNKNOWN` (timeout, unsupported constructs), Tyr falls back to empirical testing with curated edge-case inputs -- boundary values, empty lists, single-element arrays, and random samples.

**Counterexample-Guided Self-Correction (CGSC):**
When used interactively (via the API or VS Code extension), Tyr feeds discovered counterexamples back to the LLM, allowing up to 3 correction rounds before reporting a final verdict.

## Repository Structure

```
tyr/
|-- backend/                        # Core verification engine
|   |-- main.py                     #   FastAPI server + CGSC loop
|   |-- config.py                   #   BMC bounds, timeouts, sentinels
|   |-- llm_service.py              #   LLM API integration (Groq)
|   |-- symbolic/                   #   AST-to-Z3 translator
|   |-- verifier/                   #   Equivalence checker + concrete fallback
|   `-- tests/                      #   Regression test suite
|
|-- src/
|   |-- generators/                 # Stage 1: LLM code generation
|   |   `-- generate_llm_benchmark.py
|   `-- evaluators/                 # Stage 2: Formal verification
|       `-- verify_llm_results.py
|
|-- scripts/
|   `-- build_dataset.py            # Generates tyr_benchmark_250.json
|
|-- data/
|   |-- benchmarks/                 # 250 hand-curated O(N^2) problems
|   |   `-- tyr_benchmark_250.json
|   |-- raw/                        # Stage 1 output (11 CSVs)
|   `-- verified/                   # Stage 2 output (11 CSVs) + analysis tools
|       |-- *.csv                   #   Verified results per model
|       |-- analyze_metrics.py      #   Per-model summary statistics
|       |-- generate_graphs.py      #   Publication-ready comparison chart
|       `-- find_bug.py             #   SAT case inspector
|
`-- vscode-extension/               # VS Code integration with WebView UI
    `-- src/extension.ts
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/tyr.git
cd tyr
```

Create and activate a virtual environment:

```powershell
# Windows (PowerShell) — use the official Python installer, NOT MSYS2/MinGW
python -m venv .venv
.\.venv\bin\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r backend/requirements.txt
pip install tqdm python-dotenv openai google-genai pandas matplotlib numpy
```

> **Windows users:** If `z3-solver` or `numpy` fails to build, you are likely using MSYS2/MinGW Python instead of the [official CPython installer](https://www.python.org/downloads/). Verify with `python -c "import sys; print(sys.executable)"` -- it should show `AppData\Local\Programs\Python\`, not `msys64\`.

### 2. Configure API keys

Create a `.env` file in the project root:

```env
# GitHub Models (powers 9 of 11 benchmark models via Azure AI Inference)
GITHUB_TOKEN=your-github-pat-here

# Google Gemini (for gemini-2.5-pro, gemini-2.5-flash)
GEMINI_API_KEY=your-gemini-key-here
```

### 3. Run the verification engine

```bash
# Start the Tyr backend server
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

```bash
# Verify a single code pair via the API
curl -X POST http://localhost:8000/verify \
  -H "Content-Type: application/json" \
  -d '{"code": "def two_sum(nums, t):\n  for i in range(len(nums)):\n    for j in range(i+1,len(nums)):\n      if nums[i]+nums[j]==t: return 1\n  return 0"}'
```

### 4. Reproduce the benchmark

```bash
# Stage 1: Generate LLM solutions (all 11 models)
python src/generators/generate_llm_benchmark.py --suite all

# Stage 2: Verify all results with Tyr
python src/evaluators/verify_llm_results.py --all

# Analyze results
cd data/verified && python analyze_metrics.py
```

## Detailed Guides

| Guide | Description |
|:------|:------------|
| [Benchmark Pipeline](docs/BENCHMARK_GENERATION.md) | Running Stage 1 (LLM generation) and Stage 2 (formal verification) |
| [Analysis & Graphs](docs/GRAPH_GENERATION.md) | Reproducing charts and statistics from verified results |

## Verification Bounds

Tyr uses Bounded Model Checking, which means verification is exhaustive **within defined bounds**:

| Parameter | Default | Description |
|:----------|:-------:|:------------|
| `MAX_BMC_LENGTH` | 5 | Maximum list length in symbolic domain |
| `MAX_SYMBOLIC_RANGE` | 10 | Maximum `range()` iterations in for-loops |
| `MAX_LOOP_UNROLL` | 30 | Maximum while-loop unroll depth |
| `Z3_TIMEOUT_MS` | 10,000 | Z3 solver timeout (milliseconds) |
| `CONCRETE_EXEC_TIMEOUT_S` | 5 | Per-function execution timeout in fallback |
| `MAX_CORRECTION_ROUNDS` | 3 | CGSC self-correction attempts |

These can be overridden via environment variables (e.g., `TYR_MAX_BMC_LENGTH=8`).

## VS Code Extension

The Tyr VS Code extension provides one-click verification from your editor:

1. Select a Python function in the editor
2. Right-click and choose **Tyr: Optimize & Verify**
3. View the result in a rich WebView panel with:
   - Side-by-side diff of original vs. optimized code
   - Formal verification verdict with counterexample details
   - Big-O complexity comparison
   - Full CGSC audit trail

Requires the Tyr backend running locally (`uvicorn main:app --port 8000`).

## Citation

If you use Tyr in your research, please cite:

```bibtex
@INPROCEEDINGS{11822309,
  author={Bind, Pankaj Kumar and Patel, Urvisha},
  booktitle={2026 International Conference on Converging Intelligence (CICON)}, 
  title={An Automated Formal Verification Tool for LLM-Generated Asymptotic Code Optimizations}, 
  year={2026},
  pages={1-6},
  keywords={Modeling;Codes;Optimization;Printing;Testing;Programming;Large language models;Equations;Concrete;Tools;Asymptotic Optimization;Bounded Model Checking;Formal Verification;Large Language Models;Program Equivalence;SMT Solvers},
  doi={10.1109/CICON71191.2026.11822309}}

```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
