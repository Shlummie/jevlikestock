import asyncio
import copy
import json
from dataclasses import replace
import httpx
import pytest
from jevpaper.config import Config, HORIZONS
from jevpaper.core import Core
from jevpaper.engine import Engine
from jevpaper.fixture import candle_fixture
from jevpaper.indicators import Indicators, ema, rsi
from jevpaper.jev import call_once, payload
from jevpaper.security import Redactor
from test_experiment import BASE, bookmsg, event, warmed, request


def test_wilder_rsi_matches_hand_worked_reference_and_edge_cases():
    closes = [44.34,44.09,44.15,43.61,44.33,44.83,45.10,45.42,45.84,46.08,45.89,46.03,45.61,46.28,46.28,46.00]
    assert rsi(closes[:15], 14) == pytest.approx(70.464135021097)
    assert rsi(closes, 14) == pytest.approx(66.249618553555)
    assert rsi([100] * 100, 14) == 50
    assert rsi(list(range(1, 100)), 14) == 100
    assert rsi(list(range(100, 1, -1)), 14) == 0
    assert rsi([1, 2], 14) is None
    assert ema([1,2,3,4,5], 3) == [None,None,2,3,4]


def test_macd_linear_ramp_has_known_line_signal_and_zero_histogram():
    cfg = Config()
    bars = candle_fixture(BASE)
    for i, b in enumerate(bars):
        b['c'] = 100 + i
    state = Indicators(cfg)
    assert state.ingest(bars, 0, BASE)
    m = state.snapshot(0, BASE)['macd']
    assert m['line_usd'] == pytest.approx(7)
    assert m['signal_usd'] == pytest.approx(7)
    assert m['histogram_usd'] == pytest.approx(0)
    assert m['signal_cross'] == 'none'
    assert m['line_bps_of_close'] == pytest.approx(7 / 349 * 10000)


def test_macd_reports_a_cross_from_the_previous_completed_bar():
    bars = candle_fixture(BASE)
    for b in bars:
        b['c'] = 100
    bars[-1]['c'] = 110
    state = Indicators(Config())
    state.ingest(bars, 0, BASE)
    assert state.snapshot(0, BASE)['macd']['signal_cross'] == 'bullish'


def test_partial_and_future_bars_never_enter_or_become_closed_without_new_receipt():
    state = Indicators(Config())
    bars = candle_fixture(BASE)
    partial = {**bars[-1], 't': int(BASE * 1000), 'T': int(BASE * 1000) + 59999, 'c': 900000}
    assert state.ingest(bars + [partial], 1, BASE + 1)
    view = state.snapshot(1, BASE + 1)
    assert view['last_closed_bar_unix_ms'] == int(BASE * 1000) - 1
    assert view['last_close_usd'] != 900000
    assert state.snapshot(61, BASE + 61)['last_close_usd'] == view['last_close_usd']
    assert state.snapshot(.9, BASE + 1)['status'] == 'unavailable'
    assert state.snapshot(1, BASE)['status'] == 'unavailable'
    assert state.snapshot(76, BASE + 76)['status'] == 'stale'
    assert state.snapshot(76, BASE + 76)['rsi'] is None


@pytest.mark.parametrize('defect', ['gap','nan','inf','wrong_symbol','wrong_interval','boundary','duplicate','row','overflow'])
def test_malformed_or_nonconsecutive_history_cannot_be_used(defect):
    bars = candle_fixture(BASE, 251)
    if defect == 'gap':
        bars.pop(-5)
    elif defect in ('nan','inf'):
        bars[-1]['c'] = defect
    elif defect == 'wrong_symbol':
        bars[-1]['s'] = 'ETH'
    elif defect == 'wrong_interval':
        bars[-1]['i'] = '5m'
    elif defect == 'boundary':
        bars[-1]['T'] += 1
    elif defect == 'row':
        bars[-1] = None
    elif defect == 'overflow':
        for b in bars:
            b['c'] = 1e308
    else:
        bars += [{**bars[-1], 'c': 1}]
    state = Indicators(Config())
    assert not state.ingest(bars, 0, BASE)
    assert state.snapshot(0, BASE)['status'] == 'unavailable'


def test_missing_or_stale_indicators_block_snapshots_and_fresh_history_restores_them():
    c = Core(Config(), 'indicators')
    for i in range(121):
        c.apply(event(i / 2, 'market', bookmsg(i / 2)))
    assert c.make_snapshot() is None
    assert 'candle' in c.available()
    c.apply(event(60, 'candle_history', {'candles': candle_fixture(BASE + 60)}))
    assert c.make_snapshot()['technical_indicators']['status'] == 'ready'
    for i in range(121, 273):
        c.apply(event(i / 2, 'market', bookmsg(i / 2)))
    assert c.make_snapshot() is None
    assert 'stale' in c.available()
    c.apply(event(136, 'candle_history', {'candles': candle_fixture(BASE + 136)}))
    assert c.make_snapshot() is not None


def test_exact_indicator_state_is_sent_once_for_all_five_questions_and_remains_frozen():
    c = warmed()
    original = copy.deepcopy(request(c))
    c.apply(event(61, 'candle_history', {'candles': candle_fixture(BASE + 61)}))
    assert c.requests['r']['snapshot'] == original
    sent = []
    def transport(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={})
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            await call_once(client, 'mock-key', payload(c.cfg, original), 2, Redactor('mock-key'))
    asyncio.run(run())
    assert len(sent) == 1
    assert json.loads(sent[0]['state'])['technical_indicators'] == original['technical_indicators']
    assert len(sent[0]['questions']) == 2 * len(HORIZONS) == 10
    assert all('technical_indicators.rsi' in q['instructions'] and 'technical_indicators.macd' in q['instructions']
               for q in sent[0]['questions'].values())


def test_public_candle_polling_does_not_append_to_a_stopped_session(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / 'indicators.sqlite'))
    monkeypatch.setattr(module, 'read_key', lambda: '')
    engine = Engine(cfg, autostart=False)
    engine.core = Core(cfg, 'stopped')
    engine.core.status = 'stopped'
    events = []
    monkeypatch.setattr(engine, '_event', lambda *args, **kwargs: events.append(args))
    async def info(client, body):
        assert body['type'] == 'candleSnapshot'
        return candle_fixture(module.time.time())
    async def stop_after_iteration(seconds):
        engine.halt.set()
    monkeypatch.setattr(module, 'public_info', info)
    monkeypatch.setattr(module.asyncio, 'sleep', stop_after_iteration)
    asyncio.run(engine._candles(None))
    assert events == []
    assert engine.preview_indicators.rows
    engine.halt.clear()
    engine.shutdown()


def test_indicator_config_rejects_unusable_periods():
    for changes in ({'macd_fast_period':26}, {'rsi_period':14.5}, {'indicator_history_bars':30},
                    {'indicator_interval':'1s'}, {'indicator_max_age_s':500}):
        with pytest.raises(ValueError):
            replace(Config(), **changes)
