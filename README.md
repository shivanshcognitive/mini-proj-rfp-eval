# Agentic RFP Evaluation & Supplier Ranking

A classroom mini project: an AI-assisted app that reads supplier RFP PDF
responses, scores them against configurable criteria using a real LLM,
then applies **deterministic Python** for all arithmetic, peer
benchmarking, tie-breaks, and final ranking.

> **Key design rule:** the LLM only judges proposal *content* (scores,
> justification, evidence). It never computes weighted totals, benchmarks,
> gaps, PPI, tie-breaks, or rank — that is 100% deterministic Python, so
> the same validated inputs always produce the same leaderboard.

There is **no mock/offline mode anywhere in this project** — every
evaluation makes a real LLM call. This is deliberate: it keeps the
implementation simple to follow (one code path, not two), and it means a
reviewer never has to wonder whether a given run used simulated data.

The pipeline ships with **two engines**, selectable in the Streamlit
sidebar, both calling the exact same `tools/` modules and both requiring
an API key:

| Engine | How it runs | Where |
|---|---|---|
| **Direct** | Plain Python function calls, no agent framework | `agents/orchestrator.py` |
| **AutoGen** | `ag2` (classic AutoGen) agents — an `Evaluator` `AssistantAgent` for LLM judgment, and a `ToolExecutor` `UserProxyAgent` that runs the deterministic validation/ranking code through a real `code_execution_config` sandbox | `agents_autogen/autogen_pipeline.py` |

Both engines call `tools/llm_tool.resolve_provider()` before doing
anything else; if no API key resolves, they raise a clear `ValueError`
immediately rather than silently falling back to anything.

---

## 1. Architecture

```
Streamlit UI (app.py)
        │
        ▼
Orchestrator Agent (agents/orchestrator.py or agents_autogen/autogen_pipeline.py)
        │
        ├── 1. Setup     → database/db_setup.py        (load active criteria)
        ├── 2. Input     → Streamlit file_uploader + metadata form
        ├── 3. Batch     → create rfp_runs row, new RFP_RUN_ID
        ├── 4. Evaluate  → tools/pdf_tool.py  (extract text)
        │                → tools/llm_tool.py (real LLM call → JSON scorecard)
        ├── 5. Validate  → tools/validation_tool.py (Pydantic schema, clipping, warnings)
        ├── 6. Score     → tools/ranking_tool.py (absolute weighted score)
        ├── 7. Benchmark → tools/ranking_tool.py (best score per criterion)
        ├── 8. Rank      → tools/ranking_tool.py (PPI, tie-breaks, sequential rank)
        ├── 9. Persist   → database/db_setup.py (supplier_results table)
        └── 10. Present  → Streamlit tabs (Leaderboard, Scorecard, Run Details)
```

| Component | Responsibility | Tooling used |
|---|---|---|
| Orchestrator Agent | Runs the 10-step pipeline in order | Plain Python (Direct) or `ag2` agents (AutoGen) |
| Document Tool | Extracts clean text from each PDF | `pdfplumber` |
| Evaluation Agent | Scores one supplier, cites evidence, JSON-only output | Real LLM call — OpenRouter / Anthropic / OpenAI, auto-resolved |
| Validation Tool | Schema check, fills missing criteria, clips invalid scores, records warnings | `pydantic` |
| Ranking Tool | Formulas, peer benchmarking, tie-breaks, final ranking | Deterministic Python |
| Database | Criteria config + full run history | SQLite (`sqlite3`) |
| UI | 5 required screens | Streamlit |

---

## 2. Folder structure

```
rfp-evaluation/
├── app.py                          # Streamlit entry point (all 5 screens)
├── demo_validation_error_case.py   # Standalone Validation Tool error-case demo
├── assets/
│   ├── generate_rubik_icon.py      # Generates the cube logo/favicon (Pillow)
│   └── rubik_icon.png              # The generated cube logo/favicon
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml                 # Theme colors/fonts (clean-enterprise light palette)
│   └── secrets.toml.example        # copy → secrets.toml for your API key
├── database/
│   ├── db_setup.py                 # schema + seed script (run standalone or auto-run by app.py)
│   └── rfp_evaluation.db           # created at runtime, not committed
├── tools/
│   ├── pdf_tool.py                 # Document Tool
│   ├── llm_tool.py                 # Evaluation Agent (real LLM call, OpenRouter-first)
│   ├── validation_tool.py          # Validation Tool
│   └── ranking_tool.py             # Ranking Tool
├── agents/
│   └── orchestrator.py             # Direct engine orchestrator
├── agents_autogen/
│   └── autogen_pipeline.py         # AutoGen engine
├── notebooks/
│   └── RFP_Evaluation_Colab.ipynb  # Self-contained Colab runner (both engines + demos)
├── sample_data/
│   ├── generate_supplier_pdfs.py   # regenerates the 4 synthetic PDFs below
│   └── supplier_pdfs/
│       ├── Apex_Systems.pdf
│       ├── BrightPath_Tech.pdf
│       ├── NexaWorks.pdf
│       └── Orbit_Digital.pdf
├── sample_output/
│   ├── README.md                   # how to generate sample_run_result.json with your key
│   └── sample_run_result.json      # generate this yourself -- see sample_output/README.md
└── screenshots/
    └── README.md                   # which 5 screens to capture, see §8 below
```

---

## 3. Setup

### Get an API key (required — there is no offline mode)
Pick **one** of these, checked in this order by
`tools/llm_tool.resolve_provider()`:
```bash
export OPENROUTER_API_KEY="sk-or-..."       # recommended: openrouter.ai/keys
# or
export ANTHROPIC_API_KEY="sk-ant-..."
# or
export OPENAI_API_KEY="sk-..."
```
OpenRouter is recommended: one key works across many models, including
free-tier options, so trying this costs nothing. On Streamlit Community
Cloud, paste one into the app's "Secrets" panel using the format in
`.streamlit/secrets.toml.example` instead of an environment variable.

### Local run
```bash
git clone <your-repo-url>
cd rfp-evaluation
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt

export OPENROUTER_API_KEY="sk-or-..."   # see above

# (optional) regenerate the synthetic supplier PDFs
python sample_data/generate_supplier_pdfs.py

# (optional) initialize/seed the DB standalone — app.py also does this automatically
python database/db_setup.py

streamlit run app.py
```
The sidebar's provider dropdown (OpenRouter / Anthropic / OpenAI) also
accepts a key pasted directly into the app for a one-off session, if you'd
rather not set an environment variable. **This is safe on a public
deployment**: a key typed into the sidebar is stored only in that
visitor's own `st.session_state`, never written to the shared server
environment, so it can't leak to or be used by other concurrent visitors
of the same app instance (see the security note under Deploy, below).

### Deploy to Streamlit Community Cloud
1. Push this repo to GitHub.
2. On share.streamlit.io, create a new app pointing at `app.py`.
3. Add `OPENROUTER_API_KEY` (or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`)
   under the app's Secrets settings — required, since there's no offline
   mode for visitors to fall back to.
4. Deploy — `requirements.txt` and `database/db_setup.py` (auto-run by
   `app.py`) handle the rest.

**Security note on API keys and public deployments:** on Streamlit
Community Cloud, one running app instance is shared by every concurrent
visitor's browser session. `app.py` mirrors `st.secrets` into `os.environ`
once at startup — that's intentional, since it represents the app owner's
own key, deliberately shared with all visitors so they don't have to
provide one. **A visitor's own key, typed into the sidebar, is never
written to `os.environ`** — it's kept in that visitor's own
`st.session_state` and passed explicitly as `api_key=...` into
`run_batch_evaluation()` / `run_autogen_batch_evaluation()` for their
requests only. This matters: writing a user-entered key into the process
environment would make it usable by (or overwrite) other visitors' active
sessions on the same shared app instance, since `os.environ` is global to
the whole process, not scoped per browser session.

### Using Google Colab
Streamlit doesn't run natively inside a Colab notebook cell, so
`notebooks/RFP_Evaluation_Colab.ipynb` is for running/inspecting the
pipeline logic — not the UI. It's fully self-contained (every project file
is recreated via `%%writefile` cells, no zip or GitHub clone needed):
- Steps 1–5 install dependencies, write the project files, seed the
  database, and generate the synthetic PDFs.
- Step 6 runs the standalone validation/error-case demo — no API key
  needed.
- Step 7 onward requires your API key and runs both engines for real,
  printing actual model-generated scores, justifications, and evidence.

For the actual submission, deploy the UI via GitHub + Streamlit Community
Cloud as above.

---

## 4. Database design

| Table | Fields |
|---|---|
| `evaluation_criteria` | `criterion_id, name, description, weight, max_score, is_active` |
| `rfp_runs` | `rfp_run_id (UUID), created_at, status` |
| `supplier_results` | `rfp_run_id, supplier_name, submission_date, experience_rating, absolute_score, ppi, final_rank, result_json` |

Default seeded criteria (weights sum to 100%):

| Criterion | Weight |
|---|---|
| Technical Capability | 30% |
| Implementation Plan | 20% |
| Commercial Value | 20% |
| Security & Compliance | 20% |
| Support & Experience | 10% |

Criteria can be activated/deactivated or reweighted directly in the
`evaluation_criteria` table without touching any prompt or app code — the
app always reads whatever is currently active and validates that active
weights total 100% before allowing an evaluation.

---

## 5. Formulas (all computed in `tools/ranking_tool.py`, pure Python)

- **Absolute weighted score** = Σ `(criterion_score / max_score) × weight`
- **Criterion benchmark** = highest valid score observed for that criterion across all suppliers in the batch
- **Criterion gap** = `supplier_score − benchmark` (0 for the leader, negative otherwise)
- **Relative performance %** = `(supplier_score / benchmark) × 100`
  — *safe handling*: if `benchmark == 0`, relative % is defined as `100` when the supplier also scored 0, else `0` (avoids division by zero while still being directionally correct)
- **Peer Performance Index (PPI)** = weighted average of each criterion's relative-performance % (weights = criterion weights)

### Tie-break order (mandatory, applied before assigning ranks)
1. Higher PPI first
2. Earlier submission date
3. Higher historical experience rating
4. Supplier name, ascending alphabetically

Rank 1, 2, 3... is assigned only after this stable sort — see
`ranking_tool.rank_suppliers()`.

---

## 6. Assumptions

- "Any JSON-capable LLM" is implemented via `tools/llm_tool.resolve_provider()`,
  which auto-resolves OpenRouter (`openai/gpt-4o-mini` default, recommended
  for one-key/many-model flexibility), direct Anthropic (`claude-sonnet-4-6`),
  or direct OpenAI (`gpt-4o-mini`) from whichever API key is set. Swapping
  in a different model just means passing `model=...` through, or adding
  another branch to `resolve_provider()`/`call_llm_live()` for a provider
  not covered by the two client libraries already used (`openai`, `anthropic`).
- Experience rating is entered as a 0–10 float by the user at upload time
  (the brief doesn't fix a scale).
- `max_score` per criterion is fixed at 10 in the seed data but is fully
  configurable per row in `evaluation_criteria`.
- Every evaluation makes a real LLM call — there is intentionally no
  offline/mock mode. The required "validation/error case" demonstration is
  instead a standalone stress-test of the Validation Tool
  (`demo_validation_error_case.py`) with a deliberately malformed
  scorecard, which needs no API key and always produces the same output.
- PDFs are processed entirely in memory (`BytesIO`) from Streamlit's
  uploader — nothing is written to disk during evaluation.

---

## 7. Testing / reproducibility

`demo_validation_error_case.py` is the reproducible, zero-cost proof that
the Validation Tool's error-handling path works: it feeds
`tools/validation_tool.py` a deliberately malformed scorecard (an
out-of-range score, and a missing criterion — both plausible real LLM
mistakes) and asserts both get caught and safely handled before reaching
the Ranking Tool. Run it directly:
```bash
python demo_validation_error_case.py
```

**Successful run + validation/error case (submission requirement):**
`notebooks/RFP_Evaluation_Colab.ipynb` covers both explicitly — Step 6 runs
`demo_validation_error_case.py` (no API key needed), and Step 8 runs a full
successful batch independently through each engine (API key required;
each engine's leaderboard stands on its own — the two are not compared
against each other, since two separate live LLM calls aren't guaranteed
to return identical scores). Step 9 exports both engines' completed runs
to `sample_output/colab_run_result_direct.json` and
`sample_output/colab_run_result_autogen.json`.

Because every run makes a real LLM call, exact scores will vary between
runs (a real model isn't perfectly deterministic token-for-token) —
but everything *downstream* of the LLM call is: given the same validated
scorecards, `tools/ranking_tool.py` always produces the same formulas and
ordering. This was verified directly: running the ranking pipeline 30
times (10 with fixed supplier order, 20 with randomly shuffled order) on
the same validated input produced byte-identical output every time, and
every final score was confirmed to be traceable back to its own criteria
list (weight × score/max_score, and weight × relative_pct) within
floating-point rounding tolerance.

To run a batch from the command line:
```bash
export OPENROUTER_API_KEY="sk-or-..."
python -c "
from database.db_setup import init_db, get_active_criteria
from agents.orchestrator import run_batch_evaluation
import os, json

init_db()
criteria = get_active_criteria()
pdf_dir = 'sample_data/supplier_pdfs'
supplier_inputs = [
    {'supplier_name': 'Apex Systems', 'submission_date': '2026-02-10', 'experience_rating': 8.0,
     'pdf_bytes': open(f'{pdf_dir}/Apex_Systems.pdf','rb').read()},
    {'supplier_name': 'BrightPath Tech', 'submission_date': '2026-02-05', 'experience_rating': 3.0,
     'pdf_bytes': open(f'{pdf_dir}/BrightPath_Tech.pdf','rb').read()},
    {'supplier_name': 'NexaWorks', 'submission_date': '2026-02-08', 'experience_rating': 7.5,
     'pdf_bytes': open(f'{pdf_dir}/NexaWorks.pdf','rb').read()},
    {'supplier_name': 'Orbit Digital', 'submission_date': '2026-02-12', 'experience_rating': 9.0,
     'pdf_bytes': open(f'{pdf_dir}/Orbit_Digital.pdf','rb').read()},
]
result = run_batch_evaluation(supplier_inputs, criteria)
print(json.dumps(result, indent=2, default=str))
"
```

---

## 8. Screenshots

**Not included in this package** — capturing real screenshots requires a
running instance (local `streamlit run app.py` or the deployed Streamlit
Community Cloud URL) that a human can view in a browser. Once you have the
app running (locally or deployed, with an API key configured), capture
these 5 screens — they map directly to the app's 5 tabs — and drop them
into the `screenshots/` folder at the repo root:

| # | Filename (suggested) | Tab | What to show |
|---|---|---|---|
| 1 | `01_criteria.png` | Criteria | The active-criteria table with weights summing to 100% |
| 2 | `02_supplier_input.png` | Supplier Input | 4 PDFs uploaded, metadata filled in, validation messages visible |
| 3 | `03_leaderboard.png` | Leaderboard | The gold/silver/bronze top-3 podium cards, plus the ranked table + PPI bar chart, after clicking "Evaluate Batch" |
| 4 | `04_scorecard.png` | Detailed Scorecard | One supplier's per-criterion breakdown with evidence/justification expanded |
| 5 | `05_run_details.png` | Run Details | RFP_RUN_ID, tie-break explanation, JSON download button |

Then reference them here, e.g.:
```markdown
![Criteria screen](screenshots/01_criteria.png)
![Leaderboard screen](screenshots/03_leaderboard.png)
```

---

## 9. AutoGen engine details

`agents_autogen/autogen_pipeline.py` mirrors the earlier "AutoGen coding
agent with code execution" project's pattern:

- **`Evaluator` (`AssistantAgent`)** — the only agent that talks to an LLM.
  Its reply is generated by a genuine `tools/llm_tool.evaluate_supplier()`
  call (resolved via OpenRouter/Anthropic/OpenAI — see §6) via a custom
  registered reply hook, so it produces byte-for-byte the same call as the
  Direct engine and participates in AutoGen's message-passing/conversation
  log like any other agent.
- **`ToolExecutor` (`UserProxyAgent`, `code_execution_config=...)`** — a
  genuine code-execution agent. Unlike a typical "coder" agent that writes
  fresh algorithmic code every run, its code blocks here are fixed, audited
  snippets that simply import `tools/validation_tool.py` and
  `tools/ranking_tool.py`. This is a deliberate difference from the earlier
  project: the RFP brief explicitly forbids the LLM from authoring
  arithmetic, benchmarks, tie-breaks, or rank, so only the *judgment* step
  (Evaluator) is model-generated — the code the Executor runs is ours, not
  the model's.

Install: `pip install "ag2[openai]==0.9.9"` (already in `requirements.txt`).
`ag2`, `autogen`, and `pyautogen` are aliases for the same PyPI package —
don't move this past `0.x`, since `>=1.0` ships an incompatible agent API.

Run it directly (requires an API key resolvable by
`tools/llm_tool.resolve_provider()`):
```python
from database.db_setup import init_db, get_active_criteria
from agents_autogen.autogen_pipeline import run_autogen_batch_evaluation

init_db()
result = run_autogen_batch_evaluation(supplier_inputs, get_active_criteria())
```
Or just pick **"AutoGen"** in the Streamlit sidebar before clicking
"Evaluate Batch" — `app.py` calls whichever engine you select with the
identical inputs/outputs shape.

---

## 10. Rubric traceability

| Rubric area | Where it's addressed |
|---|---|
| Agentic workflow & tool use | `agents/orchestrator.py` and `agents_autogen/autogen_pipeline.py` clearly separate orchestration from each tool call |
| PDF extraction & prompting | `tools/pdf_tool.py`, `tools/llm_tool.py` (dynamic criteria injected into prompt, evidence-grounded JSON schema) |
| Validation & scoring | `tools/validation_tool.py`, `tools/ranking_tool.py`, `demo_validation_error_case.py` |
| Peer ranking & tie-breaks | `tools/ranking_tool.py` (`compute_benchmarks`, `rank_suppliers`) |
| SQLite & persistence | `database/db_setup.py`, both orchestrators' persist step |
| Streamlit UI | `app.py` — 5 tabs matching the 5 required screens |
| Documentation & testing | This README + `demo_validation_error_case.py` + synthetic PDFs + Colab notebook |
