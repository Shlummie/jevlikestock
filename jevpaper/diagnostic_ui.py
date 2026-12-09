"""Controlled comparison inside the existing Streamlit experiment desk."""
import json
import pandas as pd
import streamlit as st
from .diagnostic import ARMS, BUCKETS, MODEL, specification
from .replay import verify_session
from .experiment_ui import history_panel

TITLE = "Controlled 5-minute diagnostic"


def table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("No recorded observations yet.")


def render_diagnostic(engine):
    snapshot = engine.snapshot()
    current = snapshot.get("reducer_version") == 9
    view = snapshot if current else {}
    status = view.get("status", "idle")
    active = snapshot.get("status") in ("running", "stopping")
    if current and st.session_state.get("diag_loaded_session") != view["session_id"]:
        st.session_state["diag_new"] = False
        st.session_state["diag_target"] = view["sample_target"]
        st.session_state["diag_source"] = view["source"]
        st.session_state["diag_loaded_session"] = view["session_id"]
    with st.sidebar:
        st.subheader("Controlled 5-minute diagnostic")
        new = st.checkbox("Start a new campaign", value=False, key="diag_new", disabled=active) if current else True
        source = st.selectbox("Data & decisions", ["LIVE", "DEMO FIXTURE"], key="diag_source", disabled=active or (current and not new))
        target = st.number_input("Fixed scheduled snapshots", min_value=1, max_value=10000,
            value=int(view.get("sample_target", 500)), step=1, key="diag_target", disabled=active or (current and not new))
        st.caption(f"{2 * int(target):,} requests at most. One A/B pair every 5 minutes after a 60-second warm-up. Failed slots count toward the target.")
        st.caption("LIVE uses billable Jev requests; all money and positions are simulated." if source == "LIVE" else "DEMO FIXTURE uses synthetic prices and mocked answers; no API charges.")
        st.caption("Local Jev key: " + ("configured" if snapshot.get("key_configured") else "not configured; use .env"))
        completed = current and view.get("scheduled", 0) >= view.get("sample_target", 500)
        blocked = active or (current and not new and (completed or bool(view.get("fatal_reason"))))
        if st.button("Start Session" if new else "Resume Session", type="primary", width="stretch", key="diag_start", disabled=blocked):
            engine.command("start", experiment="diagnostic", source=source, sample_target=int(target), new_campaign=new)
        if st.button("Stop Session", width="stretch", key="diag_stop", disabled=not current or not active):
            engine.command("stop")
        unresolved = any(t["status"] == "open" or not t["funding_complete"] for t in view.get("tickets", []))
        if unresolved and st.button("Collect to resolve", width="stretch", key="diag_recover", disabled=active):
            engine.command("recover")
        st.caption("Stop ends new calls and drains the final original deadline plus 8 seconds. Keep the launcher running through the drain. A paused campaign resumes only when you press Resume.")
        st.divider()
        st.caption(f"Pinned model: {MODEL} · $1,000 intended notional · 1× · 300-second horizon")
        st.caption("500 scheduled snapshots need about 42 active hours. This is a diagnostic target, not a significance claim.")
    if snapshot.get("problem"):
        st.warning(snapshot["problem"])
    st.subheader("Does adding candle history help Jev?")
    st.caption("A: existing compact state · B: the identical state plus 250 closed one-minute candles. Both receive the same direction and shadow return-range questions.")
    if source == "DEMO FIXTURE":
        st.warning("DEMO FIXTURE — synthetic inputs and mocked answers. Displayed token costs are hypothetical; actual provider charges are zero. These results are not provider or market evidence.")
    cols = st.columns(5)
    for col, label, value in zip(cols, ("Scheduled", "Scored endpoints", "Pending endpoints", "Unknown endpoints", "API cost · once"),
            (f"{view.get('scheduled', 0)} / {view.get('sample_target', target)}", view.get("scored", 0),
             view.get("pending", 0), view.get("unknown_endpoints", 0), f"${view.get('api_cost', 0):.5f}")):
        col.metric(label, value)
    st.write(view.get("reason", "Ready. Start Session creates a frozen campaign; opening this panel sends no Jev requests."))
    if view.get("drain_until") is not None and status == "stopping":
        st.info(f"Final horizon draining: {max(0, view['drain_until'] - view['now']):.1f} seconds remain. Original exit deadlines remain fixed.")
    if view.get("fatal_reason"):
        st.error(view["fatal_reason"])
    models = ", ".join(view.get("returned_models", [])) or "no response yet"
    age = view.get("feed_age")
    st.caption(f"Resolved model: {models} · Fast-book receipt age: {age:.3f}s" if age is not None else f"Resolved model: {models} · No currently fresh diagnostic quote")
    if view.get("unknown_usage_calls"):
        st.warning(f"{view['unknown_usage_calls']} request costs are unknown. The displayed API amount is only the known estimate.")
    tabs = st.tabs(["Forecasts & inputs", "Paired results", "Data & execution", "Saved diagnostics"])
    with tabs[0]:
        rows = []
        for arm in ARMS:
            req = view.get("latest_arms", {}).get(arm, {})
            answers = req.get("answers") or {}
            direction = answers.get("direction_300s", {})
            ranges = answers.get("return_bucket_300s") or {}
            rows.append({"Arm": arm, "Direction": direction.get("choice"),
                "P(UP)": direction.get("probabilities", {}).get("UP"), "P(DOWN)": direction.get("probabilities", {}).get("DOWN"),
                "Most likely range": ranges.get("choice"), "Response age s": req.get("snapshot_response_age_s"),
                "Trade eligible": req.get("eligible"), "Resolved model": req.get("resolved_model"),
                "Shadow issue": answers.get("shadow_error"), "Status": req.get("reason", "Not requested")})
        table(rows)
        table([{"Return range": label, **{f"Arm {a}": (((view.get("latest_arms", {}).get(a, {}).get("answers") or {}).get("return_bucket_300s") or {}).get("probabilities", {}).get(label)) for a in ARMS}} for label in BUCKETS])
        st.caption("SIDEWAYS means the realized endpoint return is between −5 and +5 bp inclusive. It does not mean model uncertainty. These seven probabilities are shadow forecasts and do not change trades.")
        st.caption("Primary outcome uses the latest accepted fast-book quote received by the original 300-second deadline, at most 1 second old. A later quote is reported only as a separate sensitivity check.")
        if view.get("latest_primary"):
            st.json({"primary": view["latest_primary"], "later_quote_sensitivity": view.get("latest_sensitivity")})
        for arm in ARMS:
            req = view.get("latest_arms", {}).get(arm)
            with st.expander(f"Arm {arm} · exact frozen request and receipt timing"):
                if req:
                    st.json({"payload_hash": req["payload_hash"], "dispatch_at": req["dispatched_at"],
                             "response_at": req["response_at"], "payload": {**req["payload"], "state": json.loads(req["payload"]["state"])}})
                else:
                    st.caption("No scheduled request yet.")
    with tabs[1]:
        report = view.get("report", {})
        st.write("**Direction on the same paired forecast cohort**")
        table([{"System": n, **r} for n, r in report.get("paired_direction_same_cohort", {}).items()])
        st.caption("Binary accuracy reports known nonflat outcomes, with the denominator and exact flats shown. Missing forecasts stay in scheduled totals. Cash is a paper control, not a directional forecast.")
        st.write("**Shadow return ranges**")
        table([{"Arm": a, **r} for a, r in report.get("range_scores", {}).items()])
        st.caption("Brier score sums all seven squared probability errors; log loss uses natural log and a 10⁻¹⁵ floor. Lower is better. Historical base rates are frozen from prior development data only.")
        st.write("**Delayed paper results**")
        timing = st.radio("Execution comparison", ["common", "operational"], horizontal=True, key="diag_timing")
        table([r for r in report.get("performance", []) if r["timing"] == timing])
        st.caption("Common timing waits for both valid, timely responses before every system can enter. Operational timing uses each model's response receipt and each control's actual frozen-state processing time. These are alternative scenarios and must not be added together.")
        table([{k: v for k, v in r.items() if k != "uncertainty_after_api"} for r in report.get("paired_paper_contrasts", []) if r["timing"] == timing])
        st.caption("Constant UP and DOWN controls are displayed separately. No hindsight selection of the better constant is treated as tradable. Spread/depth and slippage are already in the fills; they are not deducted twice.")
        with st.expander("Day/session blocks, failures, latency and full denominators"):
            st.json(report)
        st.info("Diagnostic collection only. Block intervals require at least five observed days or session segments; otherwise coverage is insufficient. Nonoverlapping labels may still be dependent.")
    with tabs[2]:
        st.write("**Collected data excluded from both model arms**")
        frozen = view.get("last_snapshot")
        if frozen:
            st.json(frozen["evidence"]["extras"])
        else:
            st.caption("15/60/300s public trade summaries, separate top-5/top-20 book history, and optional perpetual context will be archived at each usable cutoff.")
        st.caption("Trade-side mapping remains unverified. Signed aggressor flow is null. The first trade frame of every connection is excluded as bootstrap. Depth is limited to published levels; no hidden-order or cancellation claims are made.")
        st.json(view.get("data_quality", {}))
        with st.expander("Candle and quote provenance"):
            st.json(frozen["evidence"] if frozen else {})
        with st.expander("Paper orders, delayed fills, fees and funding"):
            table(view.get("tickets", []))
            st.caption(view.get("ticket_display_note", ""))
        st.caption("Paper fees remain the frozen 4.5 bp per side assumption, with 1 bp adverse slippage per side. This is not verified account pricing. Missing hourly funding rate or pre-hour oracle leaves net P&L unknown.")
        with st.expander("Exact definitions and frozen configuration"):
            st.json(specification())
            st.json(view.get("config", {}))
            st.json(view.get("baseline", {}))
    with tabs[3]:
        saved = [m for m in snapshot.get("archives", []) if m.get("reducer_version") == 9]
        if saved:
            options = {f"{m['source']} · {m['id'][:8]}": m["id"] for m in saved}
            selected = st.selectbox("Saved diagnostic campaign", list(options), index=len(options) - 1, key="diag_saved")
            sid = options[selected]
            if st.button("Load saved diagnostic", key="diag_load", disabled=active):
                engine.command("diagnostic_load", session_id=sid)
            if st.button("Export diagnostic", key="diag_export"):
                st.session_state["diag_export_data"] = {"id": sid, "bytes": engine.journal.export(sid)}
            exported = st.session_state.get("diag_export_data")
            if exported and exported["id"] == sid:
                st.download_button("Download diagnostic ZIP", exported["bytes"], file_name=f"jev-diagnostic-{sid[:8]}.zip", mime="application/zip")
            if st.button("Verify diagnostic replay", key="diag_replay", disabled=active):
                _, check = verify_session(engine.journal, sid)
                st.session_state["diag_replay_result"] = {"id": sid, "check": check}
            check = st.session_state.get("diag_replay_result")
            if check and check["id"] == sid:
                st.json(check["check"])
        else:
            st.caption("No diagnostic has started. Your previous protocols are retained below.")
        with st.expander("Earlier protocol sessions and exports"):
            history_panel(engine, snapshot)
