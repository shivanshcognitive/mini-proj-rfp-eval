"""
app.py
Streamlit UI for the Agentic RFP Evaluation & Supplier Ranking system.

Screens (per project brief section 9):
  - Criteria            : active criteria, weights, max score
  - Supplier input      : multi-PDF upload, metadata, validation messages, Evaluate
  - Leaderboard         : rank, supplier, absolute score, PPI, date, experience
  - Detailed scorecard  : per-criterion score, benchmark, gap, relative %, evidence
  - Run details         : RFP_RUN_ID, warnings, tie-break explanation, JSON download
"""

import os
import json
import streamlit as st
import pandas as pd

from database.db_setup import init_db, get_active_criteria, active_weight_total
from agents.orchestrator import run_batch_evaluation, list_runs, load_run_from_db
from agents_autogen.autogen_pipeline import run_autogen_batch_evaluation

st.set_page_config(page_title="Agentic RFP Evaluation", layout="wide")
init_db()

# Mirror any Streamlit secrets into the environment so tools/llm_tool.py's
# resolve_provider() can find them (it checks OPENROUTER_API_KEY, then
# ANTHROPIC_API_KEY, then OPENAI_API_KEY -- see that module for details).
try:
    for _key in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if _key in st.secrets and not os.environ.get(_key):
            os.environ[_key] = st.secrets[_key]
except Exception:
    pass  # no secrets.toml present locally -- fine, the app will prompt for a key below

# ---------------------------------------------------------------- session --
if "last_result" not in st.session_state:
    st.session_state.last_result = None

st.title("Agentic RFP Evaluation & Supplier Ranking")
st.caption(
    "LLM judges proposal content only. All arithmetic, benchmarking, "
    "tie-breaks, and ranking are computed by deterministic Python."
)

with st.sidebar:
    st.header("Settings")

    engine = st.radio(
        "Pipeline engine",
        options=["Direct", "AutoGen"],
        index=0,
        help="Direct = plain Python orchestrator (agents/orchestrator.py). "
             "AutoGen = same 10 steps run through ag2 agents: an Evaluator "
             "AssistantAgent (LLM judgment only) and a ToolExecutor "
             "UserProxyAgent that runs the deterministic validation/ranking "
             "code via a real code_execution_config sandbox. Both engines "
             "always make a real LLM call and require an API key.",
    )
    if engine == "AutoGen":
        st.caption("Runs Evaluator + ToolExecutor agents; validation and "
                    "ranking execute as real code in `coding/`.")

    provider_choice = st.selectbox(
        "Provider",
        options=["OpenRouter (recommended)", "Anthropic", "OpenAI"],
        help="OpenRouter needs one key and supports many models, "
             "including free-tier options -- easiest for a class project.",
    )
    key_env_map = {
        "OpenRouter (recommended)": ("OPENROUTER_API_KEY", "openrouter"),
        "Anthropic": ("ANTHROPIC_API_KEY", "anthropic"),
        "OpenAI": ("OPENAI_API_KEY", "openai"),
    }
    target_env, provider_hint = key_env_map[provider_choice]

    # A key present in os.environ here can ONLY have gotten there from
    # Streamlit secrets (mirrored once at startup, above) -- i.e. the app
    # owner's own key, deliberately shared with every visitor. User-typed
    # keys below are NEVER written to os.environ, specifically so they
    # can't leak across concurrent sessions on a shared deployment (see
    # session_api_key below).
    owner_key_configured = bool(os.environ.get(target_env))

    if "session_keys" not in st.session_state:
        st.session_state.session_keys = {}

    session_api_key = None
    if owner_key_configured:
        st.success(f"{target_env} is configured by the app owner (Streamlit secrets).")
    else:
        entered_key = st.text_input(
            f"{target_env}", type="password",
            help="Used only for YOUR current browser session. Never written "
                 "to the shared server environment, never visible to other "
                 "visitors. Only paste your own key into an app you trust -- "
                 "if you're the one deploying this publicly, prefer setting "
                 "it in Streamlit's Secrets panel instead, so visitors never "
                 "need to enter one at all.",
        )
        if entered_key:
            st.session_state.session_keys[target_env] = entered_key
            st.success(f"{target_env} set for this browser session only.")
        else:
            st.warning(f"Enter a key for this session, or ask the app owner "
                        f"to set {target_env} in Streamlit secrets.")
        session_api_key = st.session_state.session_keys.get(target_env)

    has_key = owner_key_configured or bool(session_api_key)

    st.divider()
    st.subheader("Past runs")
    runs = list_runs()
    if runs:
        run_labels = [f"{r['created_at'][:19]} — {r['status']} — {r['rfp_run_id'][:8]}" for r in runs]
        picked = st.selectbox("Reload a previous run", ["(none)"] + run_labels)
        if picked != "(none)":
            idx = run_labels.index(picked)
            st.session_state.last_result = load_run_from_db(runs[idx]["rfp_run_id"])
    else:
        st.caption("No runs yet.")

tab_criteria, tab_input, tab_leaderboard, tab_scorecard, tab_run = st.tabs(
    ["1. Criteria", "2. Supplier Input", "3. Leaderboard", "4. Detailed Scorecard", "5. Run Details"]
)

# ------------------------------------------------------------- 1. Criteria --
with tab_criteria:
    st.subheader("Active Evaluation Criteria")
    criteria = get_active_criteria()
    total_weight = active_weight_total()

    df_crit = pd.DataFrame(criteria)[["name", "description", "weight", "max_score"]]
    df_crit.columns = ["Criterion", "Description", "Weight (%)", "Max Score"]
    st.dataframe(df_crit, use_container_width=True, hide_index=True)

    if abs(total_weight - 100) > 0.001:
        st.error(f"Active criteria weights total {total_weight}%, not 100%. "
                  f"Fix this in the evaluation_criteria table before evaluating.")
    else:
        st.success(f"Active criteria weights total {total_weight}%. Ready to evaluate.")

# --------------------------------------------------------- 2. Supplier Input --
with tab_input:
    st.subheader("Upload Supplier Proposals")
    st.write("Upload one PDF per supplier and provide their metadata below.")

    uploaded_files = st.file_uploader(
        "Supplier RFP PDFs", type=["pdf"], accept_multiple_files=True
    )

    supplier_inputs = []
    if uploaded_files:
        st.write("Enter metadata for each uploaded proposal:")
        for f in uploaded_files:
            with st.expander(f"📄 {f.name}", expanded=True):
                c1, c2, c3 = st.columns(3)
                default_name = f.name.rsplit(".", 1)[0].replace("_", " ")
                name = c1.text_input("Supplier name", value=default_name, key=f"name_{f.name}")
                sub_date = c2.date_input("Submission date", key=f"date_{f.name}")
                exp_rating = c3.number_input(
                    "Historical experience rating (0-10)", min_value=0.0, max_value=10.0,
                    value=5.0, step=0.5, key=f"exp_{f.name}"
                )
                supplier_inputs.append({
                    "supplier_name": name.strip(),
                    "submission_date": sub_date.isoformat(),
                    "experience_rating": exp_rating,
                    "pdf_bytes": f.getvalue(),
                })

    # Validation messages before allowing evaluation
    validation_msgs = []
    names_seen = set()
    for s in supplier_inputs:
        if not s["supplier_name"]:
            validation_msgs.append("A supplier is missing a name.")
        if s["supplier_name"] in names_seen:
            validation_msgs.append(f'Duplicate supplier name: "{s["supplier_name"]}".')
        names_seen.add(s["supplier_name"])

    if len(supplier_inputs) < 2:
        validation_msgs.append("Upload at least 2 supplier proposals to enable peer benchmarking.")
    if abs(active_weight_total() - 100) > 0.001:
        validation_msgs.append("Active criteria weights do not total 100% — fix before evaluating.")
    if not has_key:
        validation_msgs.append("No API key is set — enter one in the sidebar first.")

    for m in validation_msgs:
        st.warning(m)

    can_evaluate = len(supplier_inputs) >= 2 and not any(
        "missing a name" in m or "Duplicate" in m or "do not total" in m
        or "No API key is set" in m for m in validation_msgs
    )

    if st.button("▶️ Evaluate Batch", type="primary", disabled=not can_evaluate):
        progress_bar = st.progress(0, text="Starting batch evaluation...")

        def on_progress(step, total, msg):
            progress_bar.progress(step / total, text=msg)

        # Only pass an explicit api_key/provider when using a session-scoped
        # key (i.e. the owner hasn't configured Streamlit secrets for this
        # provider). Passing None here for either falls through to
        # resolve_provider()'s environment-variable check, which will find
        # the owner's key mirrored in os.environ at startup, if present.
        eval_kwargs = {"api_key": session_api_key, "provider": provider_hint} \
            if not owner_key_configured else {}

        with st.spinner(f"Running agentic evaluation workflow ({engine} engine)..."):
            if engine == "AutoGen":
                result = run_autogen_batch_evaluation(
                    supplier_inputs, get_active_criteria(),
                    progress_callback=on_progress, **eval_kwargs,
                )
            else:
                result = run_batch_evaluation(
                    supplier_inputs, get_active_criteria(),
                    progress_callback=on_progress, **eval_kwargs,
                )
        st.session_state.last_result = result
        progress_bar.progress(1.0, text="Done.")
        st.success(f"Batch complete. RFP_RUN_ID: {result['rfp_run_id']}")
        st.info("See the Leaderboard, Detailed Scorecard, and Run Details tabs.")

# --------------------------------------------------------- 3. Leaderboard --
with tab_leaderboard:
    st.subheader("Supplier Leaderboard")
    result = st.session_state.last_result
    if not result:
        st.info("Run a batch evaluation (tab 2) or reload a past run (sidebar) to see results.")
    else:
        rows = []
        for r in result["results"]:
            rows.append({
                "Rank": r["final_rank"],
                "Supplier": r["supplier_name"],
                "Absolute Score": round(r["absolute_score"], 2),
                "PPI": round(r["ppi"], 2),
                "Submission Date": r["submission_date"],
                "Experience Rating": r["experience_rating"],
                "Warnings": len(r.get("warnings", [])),
            })
        df = pd.DataFrame(rows).sort_values("Rank")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.bar_chart(df.set_index("Supplier")["PPI"])

# --------------------------------------------------- 4. Detailed Scorecard --
with tab_scorecard:
    st.subheader("Detailed Scorecard")
    result = st.session_state.last_result
    if not result:
        st.info("Run a batch evaluation (tab 2) or reload a past run (sidebar) to see scorecards.")
    else:
        supplier_names = [r["supplier_name"] for r in result["results"]]
        picked_supplier = st.selectbox("Choose a supplier", supplier_names)
        record = next(r for r in result["results"] if r["supplier_name"] == picked_supplier)

        c1, c2, c3 = st.columns(3)
        c1.metric("Final Rank", record["final_rank"])
        c2.metric("Absolute Score", round(record["absolute_score"], 2))
        c3.metric("PPI", round(record["ppi"], 2))

        crit_rows = []
        for c in record["criteria"]:
            crit_rows.append({
                "Criterion": c["name"],
                "Weight (%)": c["weight"],
                "Score": c["score"],
                "Max Score": c["max_score"],
                "Benchmark": c["benchmark"],
                "Gap": c["gap"],
                "Relative %": c["relative_pct"],
            })
        st.dataframe(pd.DataFrame(crit_rows), use_container_width=True, hide_index=True)

        st.markdown("**Evidence & Justification**")
        for c in record["criteria"]:
            with st.expander(f'{c["name"]} — score {c["score"]}/{c["max_score"]}'):
                st.write(f"**Justification:** {c['justification']}")
                st.write(f"**Evidence:** {c['evidence']}")

        if record.get("warnings"):
            st.markdown("**Validation warnings for this supplier**")
            for w in record["warnings"]:
                st.warning(w)

# --------------------------------------------------------------- 5. Run Details --
with tab_run:
    st.subheader("Run Details")
    result = st.session_state.last_result
    if not result:
        st.info("Run a batch evaluation (tab 2) or reload a past run (sidebar) to see run details.")
    else:
        st.write(f"**RFP_RUN_ID:** `{result['rfp_run_id']}`")
        st.write(f"**Created at:** {result['created_at']}")

        st.markdown("**Tie-break order applied**")
        st.markdown(
            "1. Higher PPI first\n"
            "2. Earlier submission date\n"
            "3. Higher historical experience rating\n"
            "4. Supplier name, ascending alphabetically\n\n"
            "Rank 1, 2, 3... assigned only after this stable sort."
        )

        st.markdown("**All warnings across suppliers**")
        any_warnings = False
        for r in result["results"]:
            for w in r.get("warnings", []):
                any_warnings = True
                st.warning(f"{r['supplier_name']}: {w}")
        if not any_warnings:
            st.success("No validation warnings were raised for this run.")

        st.markdown("**Download complete result**")
        json_bytes = json.dumps(result, indent=2, default=str).encode("utf-8")
        st.download_button(
            "⬇️ Download run as JSON",
            data=json_bytes,
            file_name=f"rfp_run_{result['rfp_run_id'][:8]}.json",
            mime="application/json",
        )
