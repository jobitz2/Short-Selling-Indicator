import json
import threading
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import yfinance as yf
from flask import Flask, jsonify, render_template, request

from live_trader import run as trader_run

warnings.filterwarnings('ignore')

app = Flask(__name__)
STATE_FILE = 'live_state.json'

PERIOD_CUTOFFS = {
    'today': lambda: datetime.now().replace(hour=0, minute=0, second=0, microsecond=0),
    '1w':    lambda: datetime.now() - timedelta(days=7),
    '1m':    lambda: datetime.now() - timedelta(days=30),
    '1y':    lambda: datetime.now() - timedelta(days=365),
    'all':   lambda: None,
}

# Background trader thread
_trader_thread = None


def start_trader():
    global _trader_thread
    _trader_thread = threading.Thread(
        target=trader_run,
        kwargs={'headless': True},
        daemon=True,
        name='LiveTrader',
    )
    _trader_thread.start()


def load_state():
    p = Path(STATE_FILE)
    if not p.exists():
        return {'positions': {}, 'closed_trades': [], 'event_log': [], 'trader_meta': {}}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {'positions': {}, 'closed_trades': [], 'event_log': [], 'trader_meta': {}}


def parse_time(ts):
    try:
        dt = datetime.fromisoformat(ts)
        return dt.replace(tzinfo=None)
    except Exception:
        return None


def apply_cutoff(items, time_field, cutoff):
    if cutoff is None:
        return items
    return [i for i in items if (parse_time(i.get(time_field, '')) or datetime.min) >= cutoff]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/data')
def api_data():
    period  = request.args.get('period', 'all')
    cutoff  = PERIOD_CUTOFFS.get(period, PERIOD_CUTOFFS['all'])()
    state   = load_state()

    all_pos    = state.get('positions', {})
    all_closed = state.get('closed_trades', [])
    event_log  = state.get('event_log', [])
    meta       = state.get('trader_meta', {})

    # Filter open positions by entry_time
    positions = {
        t: pos for t, pos in all_pos.items()
        if cutoff is None or (parse_time(pos.get('entry_time', '')) or datetime.min) >= cutoff
    }

    # Filter closed trades by exit_time
    closed = apply_cutoff(all_closed, 'exit_time', cutoff)

    tickers = list(positions.keys())
    results = []

    if tickers:
        try:
            raw = yf.download(
                tickers, period='1d', interval='1m',
                progress=False, group_by='ticker', threads=True,
            )
        except Exception as e:
            return jsonify({'error': str(e)}), 500

        for t in tickers:
            try:
                col   = raw['Close'] if len(tickers) == 1 else raw[t]['Close']
                price = float(col.dropna().iloc[-1])
            except Exception:
                price = 0.0

            entry    = positions[t]['entry_price']
            score    = positions[t]['entry_score']
            entry_ts = positions[t].get('entry_time', '')
            pnl_pct  = (entry - price) / entry * 100 if price > 0 else 0.0

            results.append({
                'ticker':     t,
                'entry':      round(entry, 2),
                'price':      round(price, 2),
                'pnl_pct':    round(pnl_pct, 3),
                'score':      score,
                'winning':    pnl_pct > 0,
                'entry_time': entry_ts[:16].replace('T', ' '),
            })

        results.sort(key=lambda x: x['pnl_pct'], reverse=True)

    capital = 500.0
    avg_pnl = sum(r['pnl_pct'] for r in results) / len(results) if results else 0.0
    wins    = sum(1 for r in results if r['winning'])

    closed_returns = [t['return'] * 100 for t in closed]
    closed_wins    = sum(1 for r in closed_returns if r > 0)

    summary = {
        'portfolio_value': round(capital * (1 + avg_pnl / 100), 2),
        'dollar_pnl':      round(capital * avg_pnl / 100, 2),
        'pct_pnl':         round(avg_pnl, 3),
        'wins':            wins,
        'losses':          len(results) - wins,
        'win_rate':        round(wins / len(results) * 100, 1) if results else 0.0,
        'total_positions': len(results),
        'closed_trades':   len(closed),
        'closed_wins':     closed_wins,
        'updated':         datetime.now().strftime('%H:%M:%S'),
        'period':          period,
        'trader_running':  _trader_thread is not None and _trader_thread.is_alive(),
        'market_open':     meta.get('market_open', False),
        'regime':          meta.get('regime', '—'),
        'last_scan':       meta.get('last_scan', '—'),
        'next_scan_in':    meta.get('next_scan_in', 0),
    }

    return jsonify({
        'positions':        results,
        'summary':          summary,
        'closed_trades':    closed,
        'event_log':        event_log[-20:],
        'portfolio_history': state.get('portfolio_history', []),
    })


if __name__ == '__main__':
    start_trader()
    app.run(debug=False, host='0.0.0.0', port=5001)
