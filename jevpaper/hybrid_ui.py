"""One-hour learned-model experiment in the existing Streamlit dashboard."""
import pandas as pd
import streamlit as st
from .hybrid_data import HybridConfig, STAGES
from .hybrid_run import HybridRunner

TITLE = "One-hour learned model"


@st.cache_resource
def get_hybrid_runner():
    return HybridRunner()


def render_hybrid(engine, historical):
    runner = get_hybrid_runner()
    other_active = historical.busy or engine.snapshot().get("status") in ("running", "stopping")
    saved = runner.store.studies()
    with st.sidebar:
        st.subheader("One-hour experiment")
        mode = st.selectbox("One-hour decisions", ["LIVE", "DEMO FIXTURE"], key="hybrid_mode", disabled=runner.busy)
        st.caption(r"3,665 hourly cases · \$10 estimated API cap. LIVE uses Jev; DEMO uses mocked answers and costs \$0.")
        if st.button("Prepare one-hour experiment", key="hybrid_prepare", disabled=runner.busy or other_active, width="stretch"):
            try:
                with st.spinner("Verifying July–November archives and freezing hourly inputs…"):
                    meta = runner.prepare(HybridConfig(), mode)
                st.session_state["hybrid_selected"] = meta["id"]; saved = runner.store.studies()
            except Exception as exc:
                st.error("Preparation failed: " + type(exc).__name__ + ". Archives must be available and checksum-verified; no inference was sent.")
        view = None
        if saved:
            labels = {m["id"]: f"{m['mode']} · {m['max_requests']:,} cases · {m['id'][:8]}" for m in saved}
            if st.session_state.get("hybrid_selected") not in labels:
                st.session_state["hybrid_selected"] = saved[-1]["id"]
            sid = st.selectbox("Saved one-hour experiment", list(labels), format_func=labels.get, key="hybrid_selected", disabled=runner.busy)
            view = runner.snapshot(sid)
            meta = view["metadata"]
            over_budget = meta["mode"] == "LIVE" and meta["conservative_api_estimate_usd"] > meta["config"]["max_api_usd"]
            if st.button("Start one-hour experiment" if view["attempts"] == 0 else "Resume one-hour experiment",
                         key="hybrid_start", type="primary", width="stretch",
                         disabled=runner.busy or other_active or over_budget or view["status"] in ("complete", "halted")):
                try: runner.start(sid)
                except ValueError as exc: st.error(str(exc))
                view = runner.snapshot(sid)
            if st.button("Stop and save one-hour experiment", key="hybrid_stop", disabled=not runner.busy, width="stretch"):
                runner.stop()
            st.caption("Start runs training → September selection → automatic freezing → October–November testing. Stop saves progress after in-flight calls finish.")
    st.subheader("Does Jev improve a model trained on historical prices?")
    st.write("A learns from 11 price and volume indicators. B uses the same training procedure with Jev’s one-hour probabilities added. Both train on July–August 2025, select rules on September, then stay fixed through October–November.")
    st.caption("Binance BTCUSDT perpetual · 250 completed candles per input · $1,000 fixed exposure · paper research only. Jev’s weights are unchanged.")
    if not view:
        st.info("Prepare verifies public archives and freezes the study without model calls. Paid inference begins only after Start.")
        return
    meta = view["metadata"]
    st.caption(f"Request limit: {meta['config']['requests_per_second']:g}/sec · Up to {meta['config'].get('max_inflight', 2)} in flight · Token throughput is paced separately.")
    if meta["mode"] == "DEMO FIXTURE": st.warning("DEMO FIXTURE — synthetic answers, zero provider expense. These are not Jev results.")
    cols = st.columns(4)
    for col, label, value in zip(cols, ("Status", "Stage", "Requests", "API expense"),
                                (view["status"].title(), view["stage"].title(), f"{view['attempts']} / {meta['max_requests']}", f"${view['api_cost_usd']:.5f}")):
        col.metric(label, value)
    st.caption(view.get("reason", ""))
    st.dataframe(pd.DataFrame([{"stage": s, "planned": meta["stage_counts"][s], **view["progress"][s]} for s in STAGES]).rename(columns={
        "stage": "Stage", "planned": "Planned", "attempted": "Attempted", "finished": "Finished", "valid": "Valid",
        "api_cost_usd": "API expense ($)", "unknown_costs": "Unknown costs"}), hide_index=True, width="stretch")
    st.caption(fr"Request-rate minimum: {meta['minimum_dispatch_seconds']/60:.1f} minutes. Token limits and response latency may extend this. Planning reserve: \${meta['conservative_api_estimate_usd']:.2f}; estimated cap: \${meta['config']['max_api_usd']:.2f}. This is not a provider billing guarantee.")
    if view["unknown_costs"]: st.error("Request expense is unknown. Further inference is halted.")
    tabs = st.tabs(["Test results", "Frozen models", "Inputs & export"])
    with tabs[0]:
        report = view["report"]
        if report is None:
            st.info("October and November scores remain sealed until every planned test request finishes. September only selects the rules.")
        else:
            st.write("**" + report["conclusion"]["label"] + "**")
            st.write("**Fixed exposure · hypothetical trading-cost scenarios**")
            st.dataframe(pd.DataFrame(report["performance"]), hide_index=True, width="stretch")
            path = pd.DataFrame(report["cases"])
            path.index = pd.to_datetime(path["cutoff_unix_ms"], unit="ms", utc=True)
            st.line_chart(path[[s + "_net11_usd" for s in ("A", "B", "momentum", "cash")]].cumsum(), x_label="Historical cutoff", y_label="Cumulative dollars · assumed 11 bp costs")
            st.caption("Candle-close arithmetic; no verified spread, fills or funding. Each hourly position closes before the next. This does not establish executable profit.")
            st.write("**Each held-out month**")
            st.dataframe(pd.DataFrame([{"month": month, **p} for month, values in report["monthly"].items() for p in values]), hide_index=True, width="stretch")
            st.json({"paired_differences": report["paired_net_11bp_differences"],
                     "paired_differences_20bp": report["paired_net_20bp_differences"],
                     "cost_scenarios": report["cost_scenario_conclusions"],
                     "forecast_metrics": report["forecast_metrics_same_valid_cohort"],
                     "valid_coverage": report["valid_response_fraction_by_test_month"],
                     "api_by_stage": report["api_cost_by_stage_usd"],
                     "B_after_11bp_and_all_research_API": report["B_net_11bp_including_research_api_usd"]})
    with tabs[1]:
        frozen = view["frozen_models"]
        if frozen is None:
            st.info("Models and trading thresholds freeze automatically after September development.")
        else:
            st.caption("Frozen before the first October request. July–August coefficients are not refitted on September.")
            st.json({"hash": frozen["hash"], "selected": frozen["selected"]})
            with st.expander("September candidate comparisons"):
                st.dataframe(pd.DataFrame(frozen["comparisons"]), hide_index=True, width="stretch")
    with tabs[2]:
        st.json({k: meta[k] for k in ("plan_hash", "candles_hash", "code_hash", "manifest")})
        with st.expander("Fixed protocol"):
            st.json(meta["specification"])
        if st.button("Inspect first one-hour request", key="hybrid_inspect"):
            st.session_state["hybrid_preview"] = {"sid": meta["id"], "case": runner.store.read_frozen(meta["id"], "plan")[0]}
        preview = st.session_state.get("hybrid_preview")
        if preview and preview["sid"] == meta["id"]: st.json(preview["case"])
        if st.button("Build one-hour export", key="hybrid_export", disabled=runner.busy):
            st.session_state["hybrid_export_data"] = {"sid": meta["id"], "bytes": runner.store.export(meta["id"])}
        exported = st.session_state.get("hybrid_export_data")
        if exported and exported["sid"] == meta["id"]:
            st.download_button("Download one-hour study ZIP", exported["bytes"], file_name=f"jev-hourly-{meta['id'][:8]}.zip", mime="application/zip")
