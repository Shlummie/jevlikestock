"""The operator's ten-minute run controls and six-by-four comparison."""
import html
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .experiment import HORIZONS, FILTERS, SIZING, variants, calendar
from .replay import replay, verify_session
from .run_health import assess_run


def money(value):
    return "Unknown" if value is None else f"${value:,.2f}"


def label(name, variant):
    return f"{variant['horizon'] // 60}m · {'All forecasts' if variant['filter'] == 'all' else 'Confidence ≥ 0.80'} · {variant['sizing'].replace('fixed_', '').replace('confidence_1_5_10x', 'Confidence size')}" + (" · Momentum" if variant["family"] == "momentum" else "")


def performance_rows(view):
    rows = []
    assessment = assess_run(view)
    for name, account in view.get("portfolios", {}).items():
        m = account["metrics"]
        opportunities = [o for o in view.get("opportunities", []) if o["strategy"] == name]
        measured = [o["net_trading_bps"] for o in opportunities if o["net_trading_bps"] is not None]
        trades = [t for t in view.get("trades", []) if t["strategy"] == name]
        rows.append({"Account": name, "Evidence status": assessment["label"], "Net after API $": m["fully_net_estimate"], "Trading P&L $": m["net_trading_pnl"],
            "Gross midpoint $": m.get("gross_midpoint_pnl"), "Fees $": m["fees"], "Spread/depth $": m["crossing_attribution"],
            "Slippage $": m["slippage_attribution"], "Funding $": m["funding"], "Standalone API $": m["api_cost_estimate"],
            "Closed trades": m["trade_count"], "Profitable-trade rate": m["win_rate"], "Drawdown $": m.get("run_drawdown_usd", m["drawdown_usd"]),
            "Favorable midpoint trades": sum(t.get("gross_midpoint_pnl", 0) > 0 for t in trades) if view.get("reducer_version") == 5 else None,
            "Unchanged midpoint trades": sum(t.get("gross_midpoint_pnl") == 0 for t in trades) if view.get("reducer_version") == 5 else None,
            "Turnover $": m["turnover_usd"], "Notional × seconds": m.get("notional_time_usd_seconds"),
            "Mean net bps / opportunity": sum(measured) / len(measured) if measured else None,
            "Skipped / failed entries": sum(not o["entered_intent"] or (o["order_id"] and o["net_trading_bps"] == 0 and not any(t["id"] == o["order_id"] for t in trades)) for o in opportunities),
            "Liquidations": m.get("liquidations", 0), "Unresolved": bool(account["position"] or account["pending"]),
            "Cumulative net worth $": m.get("cumulative_net_worth", m["equity"] - m["api_cost_estimate"]),
            "Retired": m.get("retired", False)})
    return rows


def history_panel(engine, snapshot):
    archives = [a for a in snapshot.get("archives", []) if a.get("reducer_version", 1) < 9]
    if not archives:
        st.caption("Completed and interrupted runs will remain here.")
        return
    choices = {f"{'Jev 250 candles' if a.get('reducer_version') == 8 else 'Jev rules' if a.get('reducer_version') == 7 else 'Four rules' if a.get('reducer_version') == 6 else '10-minute' if a.get('reducer_version') == 5 else 'Legacy'} · {a['source']} · {a['id'][:8]}": a["id"] for a in archives}
    selected = st.selectbox("Saved experiment", list(choices), index=len(choices) - 1, key="ten_saved")
    sid = choices[selected]
    if st.button("Load saved comparison", key="ten_load"):
        meta = next(a for a in archives if a["id"] == sid)
        core, _ = replay(meta, engine.journal.rows(sid, True))
        st.session_state["ten_history"] = {"id": sid, "view": core.view()}
    saved = st.session_state.get("ten_history")
    if saved and saved["id"] == sid:
        assessment = assess_run(saved["view"])
        st.caption("Saved snapshot · " + assessment["label"])
        if assessment["status"] in ("no_model_requests", "no_valid_model_response"):
            st.error(assessment["message"])
        st.dataframe(pd.DataFrame(performance_rows(saved["view"])), hide_index=True, width="stretch")
    if st.button("Export Results", key="ten_export"):
        st.session_state["ten_export_data"] = {"id": sid, "bytes": engine.journal.export(sid)}
    export = st.session_state.get("ten_export_data")
    if export and export["id"] == sid:
        st.download_button("Download results ZIP", export["bytes"], file_name=f"jev-ten-minute-{sid[:8]}.zip", mime="application/zip")
    if st.button("Verify offline replay", key="ten_replay", disabled=snapshot.get("status") in ("running", "stopping") and sid == snapshot.get("session_id")):
        _, result = verify_session(engine.journal, sid)
        st.session_state["ten_replay_result"] = {"id": sid, "result": result}
    check = st.session_state.get("ten_replay_result")
    if check and check["id"] == sid:
        st.json(check["result"])


def render_experiment(engine):
    snapshot = engine.snapshot()
    timed = snapshot.get("reducer_version") == 5
    view = snapshot if timed else {}
    status = snapshot.get("status", "idle")
    active = status in ("running", "stopping")
    if active:
        st.session_state["ten_source"] = snapshot["source"]
        st.session_state["ten_mode"] = snapshot["mode"]
    with st.sidebar:
        st.subheader("10-minute experiment")
        source = st.selectbox("Data & decisions", ["LIVE", "DEMO FIXTURE"], disabled=active, key="ten_source")
        mode = st.selectbox("Experiment mode", ["development", "evaluation"], disabled=active, key="ten_mode")
        if source == "LIVE":
            st.caption("Live Hyperliquid prices + billable Jev forecasts. Paper positions only.")
        else:
            st.warning("Synthetic fixture prices and mocked forecasts. No API charges.")
        st.caption("Local Jev key: " + ("configured" if snapshot.get("key_configured") else "not configured — use .env"))
        recovery = timed and status == "unresolved" and any(p["position"] or p["pending"] for p in view.get("portfolios", {}).values())
        if st.button("Recover unresolved exposure" if recovery else "Start 10-minute experiment", type="primary", width="stretch", disabled=active, key="ten_start"):
            engine.command("start", source=source, mode=mode, experiment="confidence_leverage")
        if st.button("Pause New Entries", width="stretch", disabled=not active or snapshot.get("paused", False), key="ten_pause"):
            engine.command("pause")
        if st.button("Resume Entries", width="stretch", disabled=status != "running" or not snapshot.get("paused", False) or view.get("now", 0) >= 592, key="ten_resume"):
            engine.command("resume")
        if st.button("Flatten All Paper Positions", width="stretch", disabled=not active, key="ten_flatten"):
            engine.command("flatten")
        if st.button("Stop and Save", width="stretch", disabled=not active, key="ten_stop"):
            engine.command("stop")
        st.caption("Pause keeps forecasts running. Stop ends requests and closes positions. The timer never pauses or extends; runs never repeat automatically.")
        st.divider()
        st.caption("USD 10,000 per account · USD 1,000 isolated collateral per trade. 1× / 5× / 10× / confidence sizing.")
        st.caption("At most 95 scheduled requests · 120-attempt guard · $0.25 estimated API guard.")
        st.caption("Opening this page makes no model requests. The engine is shared across tabs.")
    if snapshot.get("problem"):
        st.warning(snapshot["problem"])
    st.subheader("Confidence × leverage · 10 minutes")
    st.caption("24 paper variants · 1, 3 and 5 minute holds · all forecasts versus raw confidence ≥ 0.80")
    if timed and view.get("source") == "DEMO FIXTURE":
        st.warning("DEMO FIXTURE RESULT — synthetic prices, mocked forecasts, zero real Jev requests.")
    if not timed:
        st.info("Ready. Start begins a 60-second warm-up, collects shared forecasts, closes positions, and stops at 10:00. Previous experiments remain in Saved runs below.")
    cols = st.columns(4)
    remaining = int(math_ceil(view.get("remaining_s", 600)))
    cols[0].metric("Time remaining", f"{remaining // 60:02d}:{remaining % 60:02d}")
    cols[1].metric("Run status", view.get("phase", "Ready") if active or not timed else view.get("completion", "Saved").capitalize())
    cols[2].metric("Shared requests", f"{view.get('requests', 0)} / 95")
    cols[3].metric("API expense · once", f"${view.get('api_cost', 0):.5f}")
    if timed:
        st.progress(min(1.0, view["now"] / 600), text=view.get("reason", ""))
        if any(p["metrics"].get("inherited_mark_path_uncertainty") for p in view["portfolios"].values()):
            st.warning("A previous run had a missing mark path. Its recorded fills and balance are carried forward, but cumulative results retain that uncertainty.")
    column_titles = ["Fixed 1×", "Fixed 5×", "Fixed 10×", "Confidence 1–5–10×"]
    cells = ['<table class="answer-table"><thead><tr><th>Hold / entry filter</th>' + ''.join(f'<th>{x}</th>' for x in column_titles) + '</tr></thead><tbody>']
    for h in HORIZONS:
        for gate in FILTERS:
            cells.append(f'<tr><td><strong>{h // 60} min</strong> · {"All forecasts" if gate == "all" else "Confidence ≥ 0.80"}</td>')
            for sizing in SIZING:
                account = view.get("portfolios", {}).get(f"jev_{h}s_{gate}_{sizing}")
                m = account["metrics"] if account else None
                net = m["fully_net_estimate"] if m else None
                detail = (f"{m['trade_count']} closed · {'OPEN' if account['position'] else 'FLAT'}" if m and m["trade_count"] else "Open position" if account and account["position"] else "No trades" if m else "Not started")
                color = "#8cc9b4" if net is not None and net > 0 else "#edaaa1" if net is not None and net < 0 else "#c6d0d8"
                cells.append(f'<td><strong style="font-size:1.08rem;color:{color}">{html.escape(money(net) if m else "—")}</strong><br><span style="color:#9eafbd">{detail}</span></td>')
            cells.append('</tr>')
    cells.append('</tbody></table>')
    st.html(''.join(cells))
    st.caption("Net change this run, including the full standalone API stream expense per model-dependent account. The actual bill is the single expense above; do not sum repeated hypothetical API costs. Confidence is not a win probability.")
    st.caption("Confidence size: below 0.80 → 1×; 0.80–0.90 → 5×; at least 0.90 → 10×. Maximum opportunities per account: 8 at 1m, 2 at 3m, 1 at 5m.")
    tabs = st.tabs(["Results & exposure", "Forecasts & feed", "Saved runs & export"])
    with tabs[0]:
        if timed:
            st.dataframe(pd.DataFrame(performance_rows(view)), hide_index=True, width="stretch")
            names = {label(n, v): n for n, v in variants().items()}
            selected = st.selectbox("Inspect account", list(names), key="ten_account")
            name = names[selected]
            p = view["portfolios"][name]
            a, b, c = st.columns(3)
            a.metric("Cumulative net worth", money(p["metrics"]["cumulative_net_worth"]))
            b.metric("Simulated liquidations", str(p["metrics"]["liquidations"]))
            c.metric("Notional × seconds", f"{p['metrics']['notional_time_usd_seconds']:,.0f}")
            rows = view.get("curve", [])
            if rows:
                fig = go.Figure(go.Scatter(x=[r["at"] for r in rows], y=[r[name] for r in rows], mode="lines", name="Net worth"))
                fig.update_layout(height=240, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor="#10171e", plot_bgcolor="#10171e", font_color="#c6d0d8", xaxis_title="Elapsed seconds", yaxis_tickprefix="$")
                st.plotly_chart(fig, width="stretch", key="ten_equity")
            if p["position"] or p["pending"]:
                st.json({"position": p["position"], "pending": p["pending"]})
            st.dataframe(pd.DataFrame([o for o in view["opportunities"] if o["strategy"] == name]), hide_index=True, width="stretch")
            trades = [t for t in view["trades"] if t["strategy"] == name]
            if trades:
                st.dataframe(pd.DataFrame(trades), hide_index=True, width="stretch")
            finished = [r for r in performance_rows(view) if r["Account"].startswith("jev_") and not r["Unresolved"] and r["Net after API $"] is not None]
            if finished and not active:
                best = max(finished, key=lambda r: r["Net after API $"])
                st.write(f"Best observed in this run: **{best['Account']}** · {money(best['Net after API $'])} · {best['Closed trades']} closed trades.")
        else:
            st.caption("Results will appear here as the run progresses. Each account retains its balance across later runs of this protocol.")
        st.caption("Momentum controls use matched times and holds. No-trade opportunities score zero; unresolved trades stay unknown. Public-mark liquidation and backstop calculations are simulations, not private exchange liquidation fills.")
    with tabs[1]:
        prices = view.get("prices", []) if active and timed else snapshot.get("preview_prices", [])
        if prices:
            fig = go.Figure(go.Scatter(x=pd.to_datetime([p["wall"] for p in prices], unit="s", utc=True),
                y=[p["mid"] if p.get("fresh", True) else None for p in prices], mode="lines", name="BTC midpoint", connectgaps=False))
            fig.update_layout(height=240, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor="#10171e", plot_bgcolor="#10171e", font_color="#c6d0d8", yaxis_tickprefix="$")
            st.caption("Experiment BTC midpoint" if active and timed else "Free public BTC midpoint preview")
            st.plotly_chart(fig, width="stretch", key="ten_price")
        if timed:
            st.write(f"Book age: {view['feed_age']} s · Mark transport age: {view['mark_transport_age']} s · Mark healthy: {view['mark_healthy']}")
            st.write(f"Errors: {view['errors']} · Unknown-cost calls: {view['unknown_usage_calls']} · Returned model: {view.get('frozen_model') or 'waiting'}")
            st.dataframe(pd.DataFrame([{"Horizon": f"{h // 60}m", **view.get("latest_answers", {}).get(f"direction_{h}s", {})} for h in HORIZONS]), hide_index=True, width="stretch")
            stats = []
            sample = st.selectbox("Forecast sample", ["Scheduled entry opportunities", "All recorded forecasts"], key="ten_forecast_sample")
            for h in HORIZONS:
                for gate in FILTERS:
                    outcomes = [f for f in view["forecast_outcomes"] if f["horizon"] == h and
                        (gate == "all" or f["confidence"] >= .8) and (sample == "All recorded forecasts" or f["scheduled_slot"] in calendar(h))]
                    counts = {k: sum(f["outcome"] == k for f in outcomes) for k in ("correct", "wrong", "unchanged", "unknown")}
                    moving = counts["correct"] + counts["wrong"]
                    stats.append({"Horizon": f"{h // 60}m", "Filter": "All" if gate == "all" else "Confidence ≥ 0.80",
                                  **counts, "Accuracy on moving outcomes": counts["correct"] / moving if moving else None})
            st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch")
            st.caption("The full forecast stream overlaps. Scheduled forecasts have the fixed 8/2/1 opportunity limits and can still be skipped by execution checks. Unchanged prices and missing endpoints are separate; unfinished horizons are not scored. This is a short descriptive comparison.")
            with st.expander("Frozen configuration, last model input and margin metadata"):
                st.json({"config": view["config"], "snapshot": view.get("last_snapshot"), "margin_metadata": view.get("margin_metadata")})
        else:
            age = snapshot.get("preview_age")
            st.caption(f"Free public book preview: {age:.1f}s old" if age is not None else "Connecting to public data")
    with tabs[2]:
        history_panel(engine, snapshot)


def math_ceil(value):
    import math
    return math.ceil(value)
