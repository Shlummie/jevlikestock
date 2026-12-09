"""Streamlit dashboard for Jev Paper Lab: paper-trading experiments with costs and evidence in view."""
from __future__ import annotations
from datetime import datetime, timezone
import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from jevpaper.config import HORIZONS, ROOT, load_config
from jevpaper.core import account_name
from jevpaper.engine import get_engine
from jevpaper.replay import replay, verify_session
from jevpaper.experiment_ui import render_experiment
from jevpaper.rules_ui import render_rules
from jevpaper.diagnostic_ui import render_diagnostic, TITLE as DIAGNOSTIC_TITLE
from jevpaper.historical_ui import render_historical, get_historical_runner, TITLE as HISTORICAL_TITLE
from jevpaper.hybrid_ui import render_hybrid, get_hybrid_runner, TITLE as HYBRID_TITLE

st.set_page_config(page_title="Jev Paper Lab", page_icon=":material/query_stats:", layout="wide",
                   initial_sidebar_state="expanded")
st.html("""<style>
.stApp {background:#10171e;color:#e8edf1}
[data-testid="stSidebar"] {background:#151f29;border-right:1px solid #2b3947}
.block-container {padding-top:6rem;padding-bottom:2rem;max-width:1600px}
[data-testid="stHeader"] {top:2.6rem}
[data-testid="stSidebar"] {margin-top:2.6rem;height:calc(100vh - 2.6rem)}
h1,h2,h3 {font-family:'Segoe UI',sans-serif;font-weight:600;letter-spacing:-.025em}
h1 {font-size:2rem !important} h3 {font-size:1.12rem !important}
.paper-banner {position:fixed;top:0;left:0;right:0;z-index:999999;background:#252c21;color:#e5edc9;
 padding:.7rem 1rem;border-bottom:1px solid #586144;font-size:.82rem;font-weight:650;text-align:center}
.desk-subtitle {color:#a6b7c7;max-width:72ch;margin:.2rem 0 1.1rem}
.statusline {color:#b6c4cf;font-size:.86rem;margin:.2rem 0 .8rem}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-size:1.65rem}
[data-testid="stMetricLabel"] {color:#b3c1cb}
[data-testid="stButton"] button {min-height:42px;border-radius:7px}
.st-key-primary_action button {background:#8cc9b4;color:#10231b;border:0;font-weight:600}
button:focus-visible {outline:2px solid #a6d7ff !important;outline-offset:3px}
.stTabs [data-baseweb="tab-list"] {gap:1.6rem}
.stTabs [data-baseweb="tab"] {font-size:.95rem}
.demo-banner {background:#423421;color:#ffe0a8;padding:.85rem 1rem;border:1px solid #8b713f;border-radius:8px}
.answer-table {width:100%;border-collapse:collapse;font-size:.8rem;font-variant-numeric:tabular-nums}
.answer-table th,.answer-table td {padding:9px 5px;text-align:right;border-bottom:1px solid #2b3947}
.answer-table th {color:#b6c7d4;font-size:.72rem;font-weight:600}
.answer-table th:first-child,.answer-table td:first-child,.answer-table td:nth-child(2) {text-align:left}
@media(max-width:760px) {.block-container {padding:6rem .8rem 1rem} h1 {font-size:1.65rem !important}}
</style>""")
st.html('<div class="paper-banner">PAPER TRADING — REAL JEV API USAGE</div>')
st.title("Jev Paper Lab")
st.html('<p class="desk-subtitle">Timed paper experiments with shared Jev forecasts, visible costs and retained results.</p>')

try:
    engine = get_engine()
except Exception as exc:
    st.error("The local engine could not open: " + type(exc).__name__ + ". Check the existing dashboard or local ledger lock.")
    st.stop()


def money(n, digits=2):
    return "Unknown" if n is None else f"${n:,.{digits}f}"


def utc(values):
    return pd.to_datetime(values, unit="s", utc=True)


def chart_base(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=5, r=12, t=12, b=5),
        paper_bgcolor="#10171e", plot_bgcolor="#10171e", font=dict(color="#b9c8d5", family="Segoe UI"),
        legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified",
        xaxis=dict(showgrid=False, title=None), yaxis=dict(gridcolor="#27343f", title=None),
        uirevision="keep-view")
    return fig


def price_chart(view, horizon=1, preview=False, strategy="jev"):
    prices = view.get("preview_prices", []) if preview else view.get("prices", [])
    fig = go.Figure()
    if prices:
        fig.add_trace(go.Scatter(x=utc([p["wall"] for p in prices]),
                       y=[p["mid"] if p.get("fresh", True) else None for p in prices],
                       name="BTC midpoint", line=dict(color="#b8cfdf", width=1.6), connectgaps=False))
        fills = [] if preview else [f for f in view.get("fills", []) if f["strategy"] == account_name(horizon, strategy)]
        for kind, color, symbol in (("ENTRY", "#8cc9b4", "triangle-up"), ("EXIT", "#e2b876", "x")):
            points = [f for f in fills if f["kind"] == kind]
            if points:
                fig.add_trace(go.Scatter(x=utc([f["filled_wall"] for f in points]), y=[f["price"] for f in points],
                              mode="markers", name=f"Paper {kind.lower()}", marker=dict(color=color, symbol=symbol, size=10)))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return chart_base(fig)


def equity_chart(view, horizon):
    fig = go.Figure()
    rows = view.get("curve", [])
    series = [(account_name(horizon, "direction"), f"{horizon}s direction-only", "#8cc9b4"),
              (account_name(horizon), f"{horizon}s cost-aware", "#e5bded"),
              (account_name(horizon, "momentum"), f"{horizon}s momentum", "#e2b876"),
               ("buy_hold", "Buy & hold", "#8bacde"), ("cash", "Cash", "#83929e")]
    for name, label, color in series:
        if rows and name in rows[-1]:
            fig.add_trace(go.Scatter(x=utc([r["wall"] for r in rows]), y=[r.get(name) for r in rows],
                           name=label, line=dict(color=color, width=2 if name.startswith(("jev_", "direction_")) else 1.3,
                                                dash="dot" if name == "cash" else "solid")))
    fig.update_yaxes(tickprefix="$", tickformat=",.2f")
    return chart_base(fig, 290)


def display_accounts(view):
    """Adapt historical names for display only; never invent unrecorded accounts."""
    if "jev" in view.get("portfolios", {}):
        mapping = {"jev": "jev_30s", "momentum": "momentum_30s"}
        view["legacy"] = True
        view["portfolios"] = {mapping.get(n, n): p for n, p in view["portfolios"].items()}
        view["curve"] = [{mapping.get(n, n): v for n, v in row.items()} for row in view["curve"]]
        for row in view.get("fills", []) + view.get("trades", []):
            row["strategy"] = mapping.get(row["strategy"], row["strategy"])
    return view


def indicator_panel(view, active):
    values = view.get("technical_indicators") if active else view.get("preview_indicators")
    st.subheader("RSI & MACD · 1-minute BTC candles")
    if not values or values.get("status") != "ready":
        st.caption((values or {}).get("reason") or "Waiting for completed public candle history.")
        return
    rsi, macd = values["rsi"], values["macd"]
    cols = st.columns(5)
    cols[0].metric(f"RSI ({rsi['period']})", f"{rsi['value']:.2f}")
    cols[1].metric("MACD · USD", f"{macd['line_usd']:.3f}")
    cols[2].metric("Signal · USD", f"{macd['signal_usd']:.3f}")
    cols[3].metric("Histogram · USD", f"{macd['histogram_usd']:.3f}")
    cols[4].metric("Closed candle age", f"{values['bar_close_age_s']:.1f}s")
    stamp = datetime.fromtimestamp((values["last_closed_bar_unix_ms"] + 1) / 1000, tz=timezone.utc).strftime("%H:%M:%S UTC")
    state = "Available to both experiments at every horizon" if active else "Free public preview; included when a new session starts"
    st.caption(f"{state}. RSI uses Wilder smoothing; MACD uses {macd['fast_period']}/{macd['slow_period']}/{macd['signal_period']} EMA periods. "
               f"Latest completed candle closed {stamp}; {values['history_bars']} closes. Updates each minute; unfinished candles are excluded.")
    if active and (view.get("last_snapshot") or {}).get("technical_indicators"):
        with st.expander("Exact indicators in the last Jev request"):
            st.json(view["last_snapshot"]["technical_indicators"])


def profit_boxes(view, strategy, label):
    st.subheader(label)
    for horizon, col in zip(HORIZONS, st.columns(5)):
        with col.container(border=True):
            st.markdown(f"**{horizon}s**")
            p = view.get("portfolios", {}).get(account_name(horizon, strategy))
            m = p["metrics"] if p else None
            st.metric("Net profit · estimate", money(m["fully_net_estimate"]) if m else "—")
            if not p:
                st.caption("Not recorded" if view.get("session_id") else "Not started")
                continue
            position = p["position"]
            state = ("LONG" if position["sign"] == 1 else "SHORT") if position else "FLAT"
            st.caption(f"{state} · {m['trade_count']} closed trades")
            st.caption("Equity " + money(m["equity"] - m["api_cost_estimate"]))
            if position:
                st.caption(f"Exit due in {max(0, position['deadline'] - view['now']):.1f}s")


def experiment_boxes(view):
    profit_boxes(view, "direction", "Direction-only · UP / DOWN")
    st.caption("UP becomes a paper LONG; DOWN becomes a paper SHORT. No abstention or confidence threshold. Fresh-data, timing and position limits still apply, and every fill pays the configured costs.")
    profit_boxes(view, "jev", "Cost-aware baseline · LONG / SHORT / NO_TRADE")


def dashboard():
    view = display_accounts(engine.snapshot())
    if view.get("reducer_version", 0) >= 5:
        st.info("The latest session uses a separate protocol. Its results remain on that experiment's panel; earlier sessions and exports are available below.")
        from jevpaper.experiment_ui import history_panel
        history_panel(engine, view)
        return
    status = view.get("status", "idle")
    active = status in ("running", "stopping")
    if active:
        st.session_state["data_source"] = view["source"]
        st.session_state["experiment_mode"] = view["mode"]
    elif "data_source" not in st.session_state and view.get("source"):
        st.session_state["data_source"] = view["source"]
        st.session_state["experiment_mode"] = view["mode"]
    with st.sidebar:
        st.subheader("Session desk")
        source = st.selectbox("Data & decisions", ["LIVE", "DEMO FIXTURE"], disabled=active, key="data_source")
        mode = st.selectbox("Experiment mode", ["development", "evaluation"], disabled=active, key="experiment_mode")
        if source == "LIVE":
            st.caption("Public Hyperliquid data + real, billable TypeSafe requests.")
        else:
            st.warning("DEMO FIXTURE: synthetic prices and mocked answers. No API charges.")
        st.caption("Local Jev key: " + ("configured" if view.get("key_configured") else "not configured — use .env"))
        if st.button("Start Session", type="primary", width="stretch", disabled=active, key="primary_action"):
            engine.command("start", source=source, mode=mode)
        if st.button("Pause New Entries", width="stretch", disabled=status != "running" or view.get("paused", False)):
            engine.command("pause")
        if st.button("Resume Entries", width="stretch", disabled=status != "running" or not view.get("paused", False)):
            engine.command("resume")
        if st.button("Flatten All Paper Positions", width="stretch", disabled=not active):
            engine.command("flatten")
        if st.button("Stop and Save", width="stretch", disabled=not active):
            engine.command("stop")
        st.caption("Pause keeps research calls billable. Flatten pauses entries and flattens every paper strategy. Stop ends calls and attempts to flatten.")
        st.divider()
        st.write("Closing this tab does not stop the engine.")
        st.caption("One backend is shared by every tab. Use Stop and Save before closing the launcher.")
        if view.get("session_id"):
            st.caption("Session " + view["session_id"][:8] + " · " + status.upper())
            st.caption("Configuration " + view["config_hash"][:12])
            st.caption("Model " + view.get("requested_model", ""))
        st.caption("Launch: .\\launch.cmd")

    if view.get("problem"):
        st.warning(view["problem"])
    if view.get("source") == "DEMO FIXTURE":
        st.html('<div class="demo-banner"><strong>DEMO FIXTURE</strong> · Synthetic history, mock decisions, simulated outcomes. No real Jev calls. Sixty seconds of synthetic history are preloaded.</div>')
    mode_text = view.get("mode", "no session")
    if not view.get("session_id"):
        age = view.get("preview_age")
        feed_status = "Public preview " + (f"{age:.1f}s old" if age is not None else "connecting")
    elif active:
        age = view.get("feed_age")
        feed_label = "Synthetic feed" if view["source"] == "DEMO FIXTURE" else "Live public feed"
        feed_status = feed_label + " " + (f"{age:.1f}s old" if age is not None else "connecting")
    else:
        saved_at = datetime.fromtimestamp(view["wall"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        feed_status = f"Saved {view['source']} history · final event {saved_at}"
    account_scope = ("Recorded 30s account only" if view.get("legacy") else
                     "Two experiments × five horizons" if not view.get("session_id") or view.get("reducer_version", 1) >= 4 else "Five cost-aware accounts recorded")
    st.html(f'<div class="statusline">{html.escape(status.upper())} · {html.escape(mode_text)} · {html.escape(feed_status)} · {account_scope} · CPU / local / paper only</div>')
    if view.get("session_id") and not active:
        preview_age = view.get("preview_age")
        preview_status = f"latest receipt {preview_age:.1f}s ago" if preview_age is not None else "connecting"
        st.caption(f"Free public preview: {preview_status}. Profit boxes show the saved session; the price chart is labeled separately.")

    if not view.get("session_id"):
        st.info("Public data preview is free. Start Session explicitly begins real Jev requests after 60 seconds of valid history. Choose DEMO FIXTURE to try the controls without API charges.")
        experiment_boxes(view)
        st.plotly_chart(price_chart(view, preview=True), width="stretch", key="preview_chart", config={"displayModeBar": False})
        cfg = load_config()
        a, b, c = st.columns(3)
        a.metric("Starting paper equity", money(cfg.starting_equity_usd))
        b.metric("Fixed target exposure", money(cfg.target_notional_usd))
        c.metric("Session request cap", f"{cfg.request_cap:,}")
        indicator_panel(view, active)
        return

    experiment_boxes(view)
    if view.get("legacy"):
        st.info("This saved session recorded only the 30s cost-aware account. New sessions run both experiments at all five horizons. Missing historical accounts are shown as not recorded.")
    elif view.get("reducer_version", 1) < 4:
        st.info("This saved session predates the direction-only comparison. Its five cost-aware accounts retain their original results and 20% API allocation. Start a new session to run both experiments.")
    else:
        st.caption("One batch returns all ten choices from the same snapshot. API cost is shared 50% per experiment, 10% per account, including NO_TRADE and holding calls. This is an allocation convention; the provider reports one batch total.")
    st.caption(f"Batch API cost: {money(view['api_cost'], 5)} estimated · {view['requests']:,} requests · {view['unknown_usage_calls']} calls with unknown usage. Net profit is this session's change, after trading costs and allocated API cost.")
    if any(p["metrics"]["funding_incomplete"] for p in view["portfolios"].values()) or view["unknown_usage_calls"]:
        st.warning("Accounting is incomplete: some funding or API usage is missing. The equity line contains only known costs; fully net profit is unknown.")
    st.caption("Crossing the spread and adverse slippage are already in fill prices. They are not deducted twice. Open P&L uses the last midpoint and excludes future exit costs.")
    select_experiment, select_horizon = st.columns(2)
    with select_experiment:
        family_label = st.selectbox("Inspect experiment", ["Direction-only", "Cost-aware baseline"],
                                   index=0 if view.get("reducer_version", 1) >= 4 else 1, key="inspect_experiment")
    with select_horizon:
        horizon = st.selectbox("Inspect horizon", HORIZONS, format_func=lambda h: f"{h} seconds", key="inspect_horizon")
    strategy = "direction" if family_label == "Direction-only" else "jev"
    jev = view["portfolios"].get(account_name(horizon, strategy))
    st.caption("These selectors change only the details shown below. New sessions run both experiments at all five horizons.")

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        use_preview = not active
        if not active:
            use_preview = st.radio("Price chart", ["Live public preview", "Saved experiment"], horizontal=True) == "Live public preview"
        st.subheader("BTC / USD · free public preview" if use_preview else f"BTC / USD · {family_label} {horizon}s fills")
        st.plotly_chart(price_chart(view, horizon, preview=use_preview, strategy=strategy), width="stretch", key="price_chart", config={"displayModeBar": False})
    with right:
        st.subheader(f"Jev decisions · {family_label}")
        rows = []
        group = "direction" if strategy == "direction" else "action"
        labels = ("UP", "DOWN") if strategy == "direction" else ("LONG", "SHORT", "NO_TRADE")
        for h in HORIZONS:
            data = view.get("latest_answers", {}).get(f"{group}_{h}s", {})
            probs = data.get("probabilities", {})
            rows.append({"Horizon": f"{h}s",
                         "Action": data.get("choice", "—"), **{k: probs.get(k) for k in labels},
                         "Confidence": data.get("confidence"), "Arrival": data.get("timing", "pending")})
        table = '<table class="answer-table"><thead><tr><th>Horizon</th><th>Choice</th>' + ''.join(f'<th>{k}</th>' for k in labels) + '</tr></thead><tbody>'
        for row in rows:
            table += '<tr><td>' + row["Horizon"] + '</td><td>' + html.escape(row["Action"]) + '</td>'
            table += ''.join('<td>' + (f'{row[k]:.3f}' if row[k] is not None else '—') + '</td>' for k in labels) + '</tr>'
        st.html(table + '</tbody></table>')
        st.caption("These are the five returned choices; this older session executed only 30s." if view.get("legacy") else
                   "Both experiments receive one shared snapshot and response time. Each paper account acts independently." if view.get("reducer_version", 1) >= 4 else
                   "This saved session returned only the five cost-aware choices.")
        with st.expander("Returned confidence & response timing"):
            st.dataframe(pd.DataFrame(rows)[["Horizon", "Confidence", "Arrival"]], hide_index=True, width="stretch")
        st.caption(("Direction probabilities describe raw price forecasts, not probabilities of profit. " if strategy == "direction" else
                    "Probabilities and confidence describe action choices, not probabilities of profit. ") +
                   "Values are displayed as returned; two-decimal rounding can make their sum differ from 1 by 0.01.")
        st.markdown("**Why no trade / current execution state**")
        reasons = view.get("direction_reasons", {}) if strategy == "direction" else view.get("horizon_reasons", {"30": view["reason"]})
        st.write(reasons.get(str(horizon), "Not recorded in this saved session"))
        if view["reason"]:
            st.caption("Session: " + view["reason"])
        with st.expander("Why each horizon traded or stayed flat"):
            st.dataframe(pd.DataFrame([{"Horizon": f"{h}s", "Last decision / execution reason": reasons.get(str(h), "Not recorded")}
                                      for h in HORIZONS]), hide_index=True, width="stretch")
        if view["warmup"] < 60 and active:
            st.progress(min(1.0, view["warmup"] / 60), text=f"Valid history: {view['warmup']:.0f} / 60 seconds")

    indicator_panel(view, active)
    tabs = st.tabs(["Performance", "Position & ledger", "Feed & API", "Experiments & export"])
    with tabs[0]:
        st.subheader(f"{horizon}s · both experiments versus benchmarks")
        st.plotly_chart(equity_chart(view, horizon), width="stretch", key="equity_chart", config={"displayModeBar": False})
        rows = []
        for name, p in view["portfolios"].items():
            m = p["metrics"]
            rows.append({"Strategy": name, "Trading P&L $": m["net_trading_pnl"], "After API $ (est.)": m["fully_net_estimate"],
                         "Max drawdown $": m["drawdown_usd"], "Exposure %": m["exposure_pct"],
                         "Turnover $": m["turnover_usd"], "Closed trades": m["trade_count"],
                         "Win rate": m["win_rate"], "Mean net trade $": m["average_net_trade"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f") for k in
                         ("Trading P&L $", "After API $ (est.)", "Max drawdown $", "Exposure %", "Turnover $", "Mean net trade $")})
        st.caption("This older session recorded the 30s Jev and momentum accounts, cash and buy & hold." if view.get("legacy") else
                   "Each horizon has a matched momentum account using its original trailing return, released at Jev's response time with the same exit deadline. Buy & hold enters at the first valid opportunity and exits on Stop/Flatten. The independent accounts are comparisons, not a combined portfolio.")
        st.info("Insufficient evidence for a profitability conclusion. Sessions and trades are dependent; overlapping second-level decisions are not independent samples. No significance or prediction-accuracy claim is made.")
    with tabs[1]:
        st.subheader(f"{family_label} · {horizon}s position and trades")
        pos = jev["position"] if jev else None
        if jev is None:
            st.caption("This horizon has no recorded paper account in the saved session.")
        cols = st.columns(4)
        cols[0].metric("Position", ("LONG" if pos["sign"] == 1 else "SHORT") if pos else "FLAT" if jev else "Not recorded")
        cols[1].metric("Entry price", money(pos["price"]) if pos else "—")
        cols[2].metric("Size BTC", f"{pos['qty']:.5f}" if pos else "0" if jev else "—")
        cols[3].metric("Exit due in", f"{max(0, pos['deadline'] - view['now']):.1f}s" if pos else "—")
        pending = [{"Strategy": n, **p["pending"]} for n, p in view["portfolios"].items() if p["pending"]]
        if pending:
            st.write("Pending paper orders")
            st.dataframe(pd.DataFrame(pending), hide_index=True, width="stretch")
        else:
            st.caption("No pending orders.")
        st.write(f"{horizon}s trade history · {family_label} and matched momentum")
        trades = [t for t in view["trades"] if t["strategy"] in (account_name(horizon, strategy), account_name(horizon, "momentum"))]
        if trades:
            st.dataframe(pd.DataFrame(trades), hide_index=True, width="stretch")
        else:
            st.caption("No completed trades in this session.")
        with st.expander("All strategy exposure / unresolved funding"):
            st.json(view["portfolios"])
    with tabs[2]:
        columns = st.columns(4)
        columns[0].metric("Feed receipt age" if active else "Feed age at final event", f"{view['feed_age']:.2f}s" if view["feed_age"] is not None else "No fresh book")
        columns[1].metric("Calls / second · last 60s", f"{view['frequency_hz']:.2f}")
        columns[2].metric("Latency p50", f"{view['latency_p50']:.3f}s" if view["latency_p50"] is not None else "—")
        columns[3].metric("Latency p95", f"{view['latency_p95']:.3f}s" if view["latency_p95"] is not None else "—")
        cap = view["config"]["request_cap"]
        st.progress(min(1.0, view["requests"] / cap), text=f"{view['requests']:,} / {cap:,} attempts (retries count)")
        st.write(f"Skipped ticks: **{view['skipped']}** · Gaps: **{view['gaps']}** · Errors: **{view['errors']}** · Expired/stale horizon answers: **{view['expired']}**")
        st.caption(f"Responses with accepted two-decimal probability rounding: {view.get('rounded_responses', 0)}. Original values are retained in the ledger.")
        st.write(f"Input tokens: **{view['tokens_in']:,}** · Output tokens: **{view['tokens_out']:,}** · Unknown-cost calls: **{view['unknown_usage_calls']}**")
        st.caption(f"Duplicate messages: {view['duplicates']} · Invalid events: {view['invalid_events']} · Out-of-order messages: {view['out_of_order']} · Trade-side semantics verified: {view['side_verified']}")
        if view["exchange_age"] is not None:
            st.caption(f"Exchange minus local receipt clock: {-view['exchange_age']:+.3f}s (includes feed delay). A configurable {view['config'].get('clock_skew_allowance_s', 2):.1f}s forward-clock allowance is applied; deadlines still use monotonic receipt time.")
        st.caption("Shared backend: " + view["worker_id"])
        st.caption("This older session allocates 100% of its batch API expense to the recorded 30s Jev account." if view.get("legacy") else
                   ("API usage is charged once per batch and allocated 10% to each of ten accounts. " if view.get("reducer_version", 1) >= 4 else
                    "This saved session allocates 20% to each of five cost-aware accounts. ") +
                   "NO_TRADE and holding calls still incur API costs. Pricing is an estimate; dollar caps reserve the configured per-request amount and stop on unknown usage.")
        with st.expander("Recent decisions and actual errors"):
            st.dataframe(pd.DataFrame(view["decisions"]), hide_index=True, width="stretch")
        with st.expander("Last snapshot and frozen configuration"):
            st.json(view["last_snapshot"])
            st.json(view["config"])
    with tabs[3]:
        st.write("Configuration hash: `" + view["config_hash"] + "`")
        st.write("Prompt hash: `" + view["prompt_hash"] + "`")
        st.caption("Requested model: " + view["requested_model"] + " · Returned: " + (", ".join(view["returned_models"]) or "none yet"))
        st.caption("The service may return only an alias. Exact model-version reproducibility is not guaranteed. Editing configuration takes effect on a new session, with a new immutable experiment record. Previous balances carry within each mode and feed.")
        choices = {f"{s['mode']} · {s['source']} · {s['id'][:8]}": s["id"] for s in view["archives"]}
        selected = st.selectbox("Saved session", list(choices), index=len(choices) - 1)
        sid = choices[selected]
        # Only assemble an archive after an explicit action; never load secrets.
        if st.button("Export Results"):
            st.session_state["export_bytes"] = engine.journal.export(sid)
            st.session_state["export_id"] = sid
        if st.session_state.get("export_bytes") and st.session_state.get("export_id") == sid:
            st.download_button("Download results ZIP", st.session_state["export_bytes"],
                               file_name=f"jev-paper-{sid[:8]}.zip", mime="application/zip")
        if st.button("Verify offline replay", disabled=active and sid == view["session_id"]):
            _, result = verify_session(engine.journal, sid)
            st.session_state["replay_result"] = result
            st.session_state["replay_id"] = sid
        if st.session_state.get("replay_result") and st.session_state.get("replay_id") == sid:
            st.json(st.session_state["replay_result"])
        if st.button("Load per-session performance"):
            summaries = []
            for meta in view["archives"]:
                core, _ = replay(meta, engine.journal.rows(meta["id"], True))
                recorded = core.view()["portfolios"]
                for family, label in (("direction", "Direction-only"), ("jev", "Cost-aware baseline")):
                    for h in HORIZONS:
                        name = "jev" if core.reducer_version == 1 and h == 30 and family == "jev" else account_name(h, family)
                        p = recorded.get(name)
                        m = p["metrics"] if p else None
                        summaries.append({"Session": meta["id"][:8], "Mode": meta["mode"], "Source": meta["source"],
                                          "Experiment": label, "Horizon": f"{h}s", "Status": core.status if m else "Not recorded",
                                          "After API $ (est.)": m["fully_net_estimate"] if m else None,
                                          "Closed trades": m["trade_count"] if m else None, "Batch calls": core.request_count,
                                          "Config": meta["config_hash"][:12]})
            st.session_state["session_summary"] = summaries
        if st.session_state.get("session_summary"):
            st.dataframe(pd.DataFrame(st.session_state["session_summary"]), hide_index=True, width="stretch")


@st.fragment(run_every="1s")
def selected_dashboard():
    current = engine.snapshot()
    active = current.get("status") in ("running", "stopping")
    historical = get_historical_runner()
    hybrid = get_hybrid_runner()
    if hybrid.busy:
        st.session_state["lab_protocol"] = HYBRID_TITLE
    elif historical.busy:
        st.session_state["lab_protocol"] = HISTORICAL_TITLE
    elif active or "lab_protocol" not in st.session_state or st.session_state["lab_protocol"] == "Four rules · 10 minutes":
        st.session_state["lab_protocol"] = (DIAGNOSTIC_TITLE if current.get("reducer_version") == 9 else "Jev rules · 10 minutes" if not active or current.get("reducer_version") in (6, 7, 8) else
            "Legacy horizons" if current.get("reducer_version", 4) < 5 else "10-minute confidence & leverage")
    with st.sidebar:
        selected_protocol = st.selectbox("Experiment", [HYBRID_TITLE, HISTORICAL_TITLE, DIAGNOSTIC_TITLE, "Jev rules · 10 minutes", "10-minute confidence & leverage", "Legacy horizons"],
            key="lab_protocol", disabled=active or historical.busy or hybrid.busy)
    if selected_protocol == HYBRID_TITLE:
        render_hybrid(engine, historical)
    elif selected_protocol == HISTORICAL_TITLE:
        render_historical(engine)
    elif selected_protocol == DIAGNOSTIC_TITLE:
        render_diagnostic(engine)
    elif selected_protocol == "Jev rules · 10 minutes":
        render_rules(engine)
    elif selected_protocol == "10-minute confidence & leverage":
        render_experiment(engine)
    else:
        dashboard()

selected_dashboard()
