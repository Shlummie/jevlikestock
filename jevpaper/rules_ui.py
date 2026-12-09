"""Jev-dependent rule families, paired exits and an explicit timer."""
import html
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .experiment_ui import history_panel, money, performance_rows
from .candle_rules import FAMILIES, HORIZONS
from .run_health import assess_run


def render_rules(engine):
    snapshot = engine.snapshot()
    current = snapshot.get("reducer_version") == 8
    view = snapshot if current else {}
    status = snapshot.get("status", "idle")
    active = status in ("running", "stopping")
    assessment = assess_run(view)
    clock = snapshot.get("feed_clock", {})
    if active:
        st.session_state["rules_source"] = snapshot["source"]
        st.session_state["rules_mode"] = snapshot["mode"]
    with st.sidebar:
        st.subheader("Jev rules · 10 minutes")
        source = st.selectbox("Data & decisions", ["LIVE", "DEMO FIXTURE"], disabled=active, key="rules_source")
        mode = st.selectbox("Experiment mode", ["development", "evaluation"], disabled=active, key="rules_mode")
        st.caption("Live Hyperliquid prices + billable Jev judgments. Paper positions only." if source == "LIVE" else "Synthetic prices and mocked judgments. Zero model charges.")
        st.caption("Local Jev key: " + ("configured" if snapshot.get("key_configured") else "not configured — use .env"))
        clock_blocked = source == "LIVE" and clock.get("blocks_start", False)
        if source == "LIVE" and clock.get("message"):
            (st.warning if clock_blocked else st.caption)(clock["message"])
        recovery = status == "unresolved" and any(p["position"] or p["pending"] for p in snapshot.get("portfolios", {}).values())
        if st.button("Recover unresolved exposure" if recovery else "Start 10-minute experiment", key="rules_start", type="primary", width="stretch", disabled=active or (clock_blocked and not recovery)):
            engine.command("start", source=source, mode=mode, experiment="jev_rules")
        if st.button("Pause New Entries", key="rules_pause", width="stretch", disabled=not active or snapshot.get("paused", False)):
            engine.command("pause")
        if st.button("Resume Entries", key="rules_resume", width="stretch", disabled=status != "running" or not snapshot.get("paused", False) or view.get("now", 0) >= 592):
            engine.command("resume")
        if st.button("Flatten All Paper Positions", key="rules_flatten", width="stretch", disabled=not active):
            engine.command("flatten")
        if st.button("Stop and Save", key="rules_stop", width="stretch", disabled=not active):
            engine.command("stop")
        st.caption("Pause stops new entries. Exit judgments and the timer continue. No automatic repeat.")
        st.divider()
        st.caption("USD 10,000 starting balance per account · USD 1,000 intended notional · fixed 1× · one position at a time.")
        st.caption("106 scheduled batches at most · 120-attempt guard · $0.25 estimated API guard. No model calls until Start.")
    if snapshot.get("problem"):
        st.warning(snapshot["problem"])
    st.subheader("Three Jev rule sets · 10 minutes")
    st.caption("9 paper accounts · 1, 3 and 5 minute horizons · target +0.30% · stop −0.15%")
    st.caption("Every Jev request includes 250 completed one-minute OHLCV candles, plus live market summaries and indicators.")
    if current and view["source"] == "DEMO FIXTURE":
        st.warning("DEMO FIXTURE RESULT — synthetic prices and mocked Jev judgments. Zero real model requests.")
    if not current:
        st.info("Ready. Start begins a 60-second warm-up and a single 10-minute experiment. Your previous runs remain in Saved runs.")
    elif assessment["status"] in ("no_model_requests", "no_valid_model_response"):
        st.error(assessment["label"] + ". " + assessment["message"])
        st.caption("The recorded timer status is preserved in the ledger. It does not establish that the experiment produced usable evidence.")
    elif active and not view.get("requests") and view.get("now", 0) >= 65:
        st.warning(assessment["message"])
    cols = st.columns(4)
    remaining = math.ceil(view.get("remaining_s", 600))
    cols[0].metric("Time remaining", f"{remaining // 60:02d}:{remaining % 60:02d}")
    cols[1].metric("Run status", assessment["label"])
    cols[2].metric("Shared requests", f"{view.get('requests', 0)} / 106")
    cols[3].metric("API expense · once", f"${view.get('api_cost', 0):.5f}")
    if current:
        st.progress(min(1.0, view["now"] / 600), text=view["reason"])
        if any(p["metrics"].get("inherited_mark_path_uncertainty") for p in view["portfolios"].values()):
            st.warning("Carried balances include an earlier incomplete price or mark path. Cumulative results retain that uncertainty.")
    cells = ['<table class="answer-table"><thead><tr><th>Rule set</th><th>1 minute</th><th>3 minutes</th><th>5 minutes</th></tr></thead><tbody>']
    for family, title in FAMILIES.items():
        cells.append(f'<tr><td><strong>{html.escape(title)}</strong></td>')
        for h in HORIZONS:
            p = view.get("portfolios", {}).get(f"{family}_{h}s")
            m = p["metrics"] if p else None
            net = m["fully_net_estimate"] if m else None
            color = "#8cc9b4" if net is not None and net > 0 else "#edaaa1" if net is not None and net < 0 else "#c6d0d8"
            state = "OPEN" if p and p["position"] else "PENDING" if p and p["pending"] else "FLAT"
            detail = f"{m['trade_count']} closed · {state}" if m else "Not started"
            evaluated = assessment["status"] != "no_model_requests"
            if not evaluated:
                detail = "Not evaluated"
            cells.append(f'<td><strong style="font-size:1.08rem;color:{color}">{html.escape(money(net) if m and evaluated else "—")}</strong><br><span style="color:#9eafbd">{detail}</span></td>')
        cells.append('</tr>')
    cells.append('</tbody></table>')
    st.html(''.join(cells))
    st.caption("Net change after execution costs and the full standalone API stream expense for each Jev-dependent account. Cash allocates no API expense. The actual bill appears once above.")
    with st.expander("The exact rules"):
        st.write("**Selective entry:** exactly one side has Jev TARGET_FIRST probability ≥ 70% for a 0.30% target before a 0.15% stop within the chosen horizon.")
        st.write("**Selective + signal exit:** the same entry, plus close when Jev chooses EXIT on two consecutive five-second updates for the same position. Both accounts must be flat before their next shared entry.")
        st.write("**Overreaction reversal:** a move of at least 0.30% in 60 seconds, no new extreme for 10 seconds, and Jev favors the reverse direction.")
        st.caption("All accounts close at the target, stop, or original horizon. Targets and stops use the filled-entry midpoint; forecasts use the snapshot midpoint. Delayed market fills can overshoot. Fees: 4.5 bps/side; adverse slippage: 1 bp/side, plus observed spread/depth and funding. These are test hypotheses; reported probabilities are uncalibrated.")
    tabs = st.tabs(["Results & paired exits", "Forecasts & feed", "Saved runs & export"])
    with tabs[0]:
        if current:
            st.dataframe(pd.DataFrame(performance_rows(view)), hide_index=True, width="stretch")
            st.write("**Does the extra exit rule help?**")
            pairs = view["paired_comparisons"]
            if pairs:
                st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")
            else:
                st.caption("Matched completed trades will appear here. A positive difference favors signal exits.")
            st.caption("Differences compare matching entry fills and net trading P&L. Both accounts carry the same standalone API expense, which cancels in the difference. Unmatched or incomplete results stay unknown.")
            names = {f"{label} · {h // 60}m": f"{family}_{h}s" for family, label in FAMILIES.items() for h in HORIZONS}
            selected = st.selectbox("Inspect account", list(names), key="rules_account")
            name = names[selected]
            p = view["portfolios"][name]
            st.metric("Cumulative net worth", money(p["metrics"]["cumulative_net_worth"]))
            if p["position"] or p["pending"]:
                st.json({"position": p["position"], "pending": p["pending"]})
            if view.get("curve"):
                fig = go.Figure(go.Scatter(x=[r["at"] for r in view["curve"]], y=[r[name] for r in view["curve"]], mode="lines"))
                fig.update_layout(height=230, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor="#10171e", plot_bgcolor="#10171e", font_color="#c6d0d8", xaxis_title="Elapsed seconds", yaxis_tickprefix="$")
                st.plotly_chart(fig, key="rules_equity", width="stretch")
            st.dataframe(pd.DataFrame([t for t in view["trades"] if t["strategy"] == name]), hide_index=True, width="stretch")
            with st.expander("Entry decisions and skipped signals"):
                st.dataframe(pd.DataFrame([o for o in view["opportunities"] if o["strategy"] == name]), hide_index=True, width="stretch")
        else:
            st.caption("The matrix will show each account’s result as the experiment runs. A cash control is included in the results table.")
    with tabs[1]:
        prices = view.get("prices", []) if active and current else snapshot.get("preview_prices", [])
        if prices:
            fig = go.Figure(go.Scatter(x=pd.to_datetime([p["wall"] for p in prices], unit="s", utc=True),
                y=[p["mid"] if p.get("fresh", True) else None for p in prices], mode="lines", connectgaps=False))
            fig.update_layout(height=240, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor="#10171e", plot_bgcolor="#10171e", font_color="#c6d0d8", yaxis_tickprefix="$")
            st.plotly_chart(fig, width="stretch", key="rules_prices")
        if current:
            st.write(f"Errors: {view['errors']} · Unknown-cost calls: {view['unknown_usage_calls']} · Returned model: {view.get('frozen_model') or 'waiting'}")
            st.caption(f"Book age: {view['feed_age']} s · Public mark healthy: {view['mark_healthy']} · Unfinished forecasts: {view['immature_forecasts']}")
            stats = []
            for h in HORIZONS:
                for side in ("LONG", "SHORT"):
                    rows = [f for f in view["forecast_outcomes"] if f["horizon"] == h and f["direction"] == side and f["probability_target_first"] >= .7]
                    known = [f for f in rows if f["outcome"] != "UNKNOWN"]
                    stats.append({"Horizon": f"{h // 60}m", "Side": side, "Forecasts ≥70%": len(rows),
                        **{k: sum(f["outcome"] == k for f in rows) for k in ("TARGET_FIRST", "STOP_FIRST", "NEITHER", "UNKNOWN")},
                        "Observed target-first fraction": sum(f["outcome"] == "TARGET_FIRST" for f in known) / len(known) if known else None})
            st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch")
            st.caption("First observed midpoint barrier within the original horizon. Missing paths are unknown. Forecasts overlap and are not independent trades; a ten-minute result cannot establish reliability.")
            with st.expander("Latest judgments, rule inputs and frozen configuration"):
                st.json({"answers": view["latest_answers"], "snapshot": view["last_snapshot"], "config": view["config"]})
        else:
            age = snapshot.get("preview_age")
            st.caption(f"Free public BTC preview: {age:.1f}s old" if age is not None else "Connecting to free public BTC data")
    with tabs[2]:
        history_panel(engine, snapshot)
