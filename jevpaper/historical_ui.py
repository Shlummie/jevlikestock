"""Historical mode in the existing Streamlit desk."""
import json
import pandas as pd
import streamlit as st
from .historical_data import HistoricalConfig, MODEL, specification
from .historical_run import HistoricalRunner

TITLE = "Historical August → September"


@st.cache_resource
def get_historical_runner():
    return HistoricalRunner()


def render_historical(engine):
    runner = get_historical_runner()
    active_live = engine.snapshot().get("status") in ("running", "stopping")
    saved = runner.store.studies()
    with st.sidebar:
        st.subheader("Accelerated historical test")
        period = st.selectbox("Development → held-out test", ["August → September 2025", "August → September 1–16, 2026"], key="hist_dates", disabled=runner.busy)
        target = st.number_input("Fixed test cases", min_value=1, max_value=10000, value=500, step=1, key="hist_target", disabled=runner.busy)
        source = st.selectbox("Historical decisions", ["LIVE", "DEMO FIXTURE"], key="hist_mode", disabled=runner.busy)
        cap = st.number_input("Estimated API cap · USD", min_value=.01, max_value=100.0, value=2.0, step=.25, key="hist_cap", disabled=runner.busy)
        st.caption("LIVE uses the local Jev key. DEMO uses fixed mocked responses on the same historical candles. No exchange trades.")
        if st.button("Prepare historical test", key="hist_prepare", disabled=runner.busy or active_live, width="stretch"):
            cfg = HistoricalConfig(sample_target=int(target), max_api_usd=float(cap), **({"development_start": "2026-08-01", "test_start": "2026-09-01", "test_end_exclusive": "2026-09-17"} if "2026" in period else {}))
            try:
                with st.spinner("Verifying archives and freezing August reference examples…"):
                    meta = runner.prepare(cfg, source)
                st.session_state["hist_selected"] = meta["id"]
                saved = runner.store.studies()
            except Exception as exc:
                st.error("Preparation failed: " + type(exc).__name__ + ". Check archive availability and the selected fixed sample count; no inference was sent.")
        if saved:
            labels = {m["id"]: f"{m['config']['test_start'][:7]} · {m['mode']} · {m['planned_slots']} cases · {m['id'][:8]}" for m in saved}
            if st.session_state.get("hist_selected") not in labels:
                st.session_state["hist_selected"] = saved[-1]["id"]
            sid = st.selectbox("Saved historical test", list(labels), format_func=labels.get, key="hist_selected", disabled=runner.busy)
            view = runner.snapshot(sid)
            if st.button("Start historical test" if view["attempts"] == 0 else "Resume historical test", type="primary", width="stretch", key="hist_start",
                         disabled=runner.busy or active_live or view["status"] in ("complete", "halted")):
                try: runner.start(sid)
                except ValueError as exc: st.error(str(exc))
                view = runner.snapshot(sid)
            if st.button("Stop and save historical test", width="stretch", key="hist_stop", disabled=not runner.busy):
                runner.stop()
            st.caption("Stop lets in-flight calls finish and saves progress. Resume sends only never-attempted requests. There is no five-minute market wait.")
        else:
            view = None
    st.subheader("Learn from earlier examples. Test later predictions.")
    st.write("August supplies a frozen reference library. September is replayed chronologically, using only the 250 candles before each selected cutoff. The computer scores Jev's predictions after the fixed test finishes.")
    st.caption("A: recent candles and indicators. B: identical input plus eight similar August examples and their known outcomes. Both use " + MODEL + ". This uses examples in each request; it does not retrain Jev's weights.")
    st.info("Historical Binance BTCUSDT perpetual candles. This tests five-minute candle-close predictions. It does not reproduce Hyperliquid order-book fills or prove that the model never saw these dates during pretraining.")
    if not view:
        st.write("Prepare the test first. Preparation only downloads public data and constructs frozen inputs; no model calls.")
        return
    meta = view["metadata"]
    if meta["mode"] == "DEMO FIXTURE":
        st.warning("DEMO FIXTURE: mocked answers on historical prices; zero provider expense. Results are not Jev performance.")
    columns = st.columns(5)
    for col, label, val in zip(columns, ("Fixed cases", "Finished pairs", "Requests", "Valid forecasts", "API expense"),
            (meta["planned_slots"], view["finished_cases"], f"{view['attempts']} / {meta['max_requests']}", view["valid"], f"${view['api_cost_usd']:.5f}")):
        col.metric(label, val)
    st.write(f"**{view['status'].title()}** · {view.get('reason', '')}")
    cfg = meta["config"]
    st.caption(f"Frozen split: {cfg['development_start']} to {cfg['test_start']} development; {cfg['test_start']} to {cfg['test_end_exclusive']} test (end exclusive). {meta['reference_count']:,} prior examples; {meta['invalid_slots']} invalid cases retained.")
    st.caption(f"At most {meta['max_requests']:,} calls. Dispatch lower bound: {meta['minimum_dispatch_seconds']/60:.1f} minutes at two calls/second; latency/rate limits can extend this. Planning cost reserve: ${meta['conservative_api_estimate_usd']:.2f}; configured estimate cap: ${cfg['max_api_usd']:.2f}.")
    if view["unknown_costs"]: st.warning("Some request expenses are unknown; new calls are halted.")
    st.caption("Resolved models: " + (", ".join(view["models"]) or "no responses yet"))
    tabs = st.tabs(["Test results", "Frozen inputs", "Archive & audit"])
    with tabs[0]:
        report = view["report"]
        if not report:
            st.info("Held-out scores remain sealed until every fixed case has been attempted. Preparation and partial results cannot tune this test.")
        else:
            st.write("**Directional accuracy on the same valid A/B cases**")
            st.dataframe(pd.DataFrame([{"system": k, **v} for k, v in report["direction_same_paired_cohort"].items()]), hide_index=True, width="stretch")
            st.write("**Seven return ranges · lower Brier and log loss are better**")
            st.dataframe(pd.DataFrame([{"system": k, **v} for k, v in report["range_same_paired_cohort"].items()]), hide_index=True, width="stretch")
            st.caption("SIDEWAYS is a realized return between −5 and +5 bp inclusive. The other fixed boundaries are ±15 and ±30 bp. Exact flats remain counted.")
            st.write("**$1,000 price exposure and hypothetical cost sensitivities**")
            st.dataframe(pd.DataFrame(report["performance"]), hide_index=True, width="stretch")
            st.caption("These are candle-close arithmetic and hypothetical 11/20bp total trading-cost scenarios. Dollar displays assume 1 USDT = 1 USD. Executable net P&L is unavailable: no historical spread, order-book fill or funding reconstruction. All API expense is allocated once per arm.")
            st.json({"paired_B_minus_A_signed_bps": report["paired_B_minus_A_signed_bps"], "paired_B_minus_A_accuracy": report["paired_B_minus_A_accuracy"],
                     "missing_pairs": report["unpaired_or_invalid"], "exact_flats": report["exact_flats_all_cases"], "response_statuses": report["response_status_counts"]})
    with tabs[1]:
        st.json({"plan_hash": meta["plan_hash"], "reference_hash": meta["reference_hash"], "candles_hash": meta["candles_hash"], "code_hash": meta["code_hash"]})
        if st.button("Inspect first frozen request pair", key="hist_inspect"):
            case = runner.store.read_plan(meta["id"])[0]
            st.session_state["hist_input_preview"] = {"sid": meta["id"], "case": case}
        preview = st.session_state.get("hist_input_preview")
        if preview and preview["sid"] == meta["id"]:
            with st.expander("Exact model inputs and provenance"):
                st.json(preview["case"])
        with st.expander("Fixed definitions"):
            st.json(meta["specification"])
    with tabs[2]:
        st.json(meta["manifest"])
        if st.button("Build historical export", key="hist_export"):
            st.session_state["hist_export_data"] = {"sid": meta["id"], "bytes": runner.store.export(meta["id"])}
        exported = st.session_state.get("hist_export_data")
        if exported and exported["sid"] == meta["id"]:
            st.download_button("Download historical study ZIP", exported["bytes"], file_name=f"jev-historical-{meta['id'][:8]}.zip", mime="application/zip")
        st.caption("Exports include frozen data, reference examples, request payloads, raw answers, timestamps, expenses, code and final scores when available. Earlier live experiments remain accessible in Experiment.")
