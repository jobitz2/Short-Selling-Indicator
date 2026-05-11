"""
Live paper trading simulation.

Runs continuously while the NYSE is open (9:30–16:00 ET).
  - Checks live prices every 60 seconds → triggers exits immediately
  - Rescans S&P 500 + NASDAQ-100 every 30 minutes → enters new shorts
  - Live terminal dashboard that refreshes every tick

Usage:  python3 live_trader.py
        python3 live_trader.py --sp400   (wider universe, ~900 tickers)

State persists in live_state.json so you can restart without losing positions.
Ctrl+C to quit cleanly.
"""

import os
import sys
import time
import json
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf
import pandas as pd

from universe import get_universe, get_sector_map
from main import (
    add_indicators,
    prepare_stock_data,
    get_short_score,
    get_spy_regime_current,
    regime_min_score,
    has_confirmation,
    is_squeeze_risk,
    near_earnings,
    SECTOR_ETFS,
    EXIT_SCORE,
    ATR_STOP_MULT,
    ATR_PROFIT_MULT,
    ATR_TRAIL_MULT,
    RSI_COVER_THRESHOLD,
    SLIPPAGE,
    CONFIRMATION_DAYS,
    MIN_HOLD_DAYS,
)

ET             = ZoneInfo('America/New_York')
PRICE_INTERVAL = 60      # seconds between live price checks
SCAN_INTERVAL  = 1800    # seconds between full universe scans (30 min)
BATCH_SIZE     = 100

MAX_PER_SECTOR = 2       # max open positions in any single GICS sector

# No new entries during these ET windows (high spread / noise periods)
ENTRY_BLACKOUT = [
    ((9, 30), (10, 0)),    # first 30 min — market open volatility
    ((15, 30), (16, 0)),   # last 30 min — position squaring
]

# Abbreviations for the dashboard
SECTOR_SHORT = {
    'Information Technology': 'Tech',
    'Health Care':            'Health',
    'Financials':             'Fin',
    'Consumer Discretionary': 'Disc',
    'Consumer Staples':       'Staples',
    'Communication Services': 'Comm',
    'Industrials':            'Indust',
    'Energy':                 'Energy',
    'Utilities':              'Util',
    'Real Estate':            'RE',
    'Materials':              'Mat',
}

STATE_FILE = 'live_state.json'

G = '\033[92m'
R = '\033[91m'
Y = '\033[93m'
B = '\033[1m'
X = '\033[0m'


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def load_state():
    p = Path(STATE_FILE)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {'positions': {}, 'closed_trades': []}


def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# Market hours
# ---------------------------------------------------------------------------

def is_market_open():
    now = datetime.now(ET)
    if now.weekday() >= 5:
        return False
    return (9, 30) <= (now.hour, now.minute) < (16, 0)


def time_to_open():
    """Seconds until next market open (9:30 ET on a weekday)."""
    now = datetime.now(ET)
    from datetime import timedelta
    candidate = now.replace(hour=9, minute=30, second=0, microsecond=0)
    if now >= candidate:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return int((candidate - now).total_seconds())


def is_entry_time_ok():
    """Return False during the open and close blackout windows."""
    now = datetime.now(ET)
    hm  = (now.hour, now.minute)
    return not any(start <= hm < end for start, end in ENTRY_BLACKOUT)


def sector_count(sector, positions, sector_map):
    """Count how many open positions belong to this GICS sector."""
    if not sector or sector == 'Unknown':
        return 0
    return sum(1 for t in positions if sector_map.get(t, 'Unknown') == sector)


# ---------------------------------------------------------------------------
# Live prices
# ---------------------------------------------------------------------------

def get_live_prices(tickers):
    if not tickers:
        return {}
    try:
        raw = yf.download(
            tickers, period='1d', interval='1m',
            progress=False, group_by='ticker', threads=True,
        )
        if raw.empty:
            return {t: 0.0 for t in tickers}
        result = {}
        for t in tickers:
            try:
                col = raw['Close'] if len(tickers) == 1 else raw[t]['Close']
                result[t] = float(col.dropna().iloc[-1])
            except Exception:
                result[t] = 0.0
        return result
    except Exception:
        return {t: 0.0 for t in tickers}


# ---------------------------------------------------------------------------
# Universe scan
# ---------------------------------------------------------------------------

def scan_for_entries(min_score, skip, headless=False):
    universe = get_universe()
    candidates = []
    total = len(universe)

    for i in range(0, total, BATCH_SIZE):
        chunk = [t for t in universe[i:i + BATCH_SIZE] if t not in skip]
        if not chunk:
            continue

        if not headless:
            sys.stdout.write(f'\r  Scanning {min(i + BATCH_SIZE, total)}/{total}...')
            sys.stdout.flush()

        try:
            raw = yf.download(
                chunk, period='1y', interval='1d',
                auto_adjust=False, progress=False,
                group_by='ticker', threads=True,
            )
        except Exception:
            continue
        if raw.empty:
            continue

        for ticker in chunk:
            try:
                if len(chunk) == 1:
                    df = raw.copy()
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(1)
                else:
                    if ticker not in raw.columns.get_level_values(0):
                        continue
                    df = raw[ticker].copy()
                df = add_indicators(df)
                if df.empty:
                    continue
                latest = df.iloc[-1]
                score = get_short_score(latest)
                # Require score on today AND yesterday (multi-day confirmation)
                if score >= min_score and len(df) >= CONFIRMATION_DAYS:
                    prev_score = get_short_score(df.iloc[-2])
                    if prev_score >= min_score:
                        candidates.append({'ticker': ticker, 'score': score, 'latest': latest, 'df': df})
            except Exception:
                continue

    if not headless:
        sys.stdout.write(f'\r  Scan complete — {len(candidates)} candidates from {total} tickers\n')
        sys.stdout.flush()
    return sorted(candidates, key=lambda c: c['score'], reverse=True)


def refresh_daily_rows(tickers):
    rows = {}
    for ticker in tickers:
        try:
            stock = prepare_stock_data(ticker, period='6mo')
            if not stock.empty:
                rows[ticker] = stock.iloc[-1]
        except Exception:
            pass
    return rows


# ---------------------------------------------------------------------------
# Exit logic
# ---------------------------------------------------------------------------

def check_exit(pos, price, daily_row):
    entry     = pos['entry_price']
    atr_pct   = pos['entry_atr_pct']
    lowest    = pos['lowest_since_entry']
    held_days = (datetime.now(ET).date() -
                 datetime.fromisoformat(pos['entry_time']).date()).days

    if price > entry * (1 + ATR_STOP_MULT * atr_pct):
        return 'stop_loss'
    if price < entry * (1 - ATR_PROFIT_MULT * atr_pct):
        return 'take_profit'
    if price > lowest * (1 + ATR_TRAIL_MULT * atr_pct):
        return 'trailing_stop'
    if held_days >= MIN_HOLD_DAYS and daily_row is not None:
        if float(daily_row['RSI']) < RSI_COVER_THRESHOLD:
            return 'rsi_bounce'
        if get_short_score(daily_row) < EXIT_SCORE:
            return 'signal_weakened'
    return None


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def draw_dashboard(state, daily_rows, live_prices, regime_label, min_entry,
                   next_scan_secs, last_scan_time, log, sector_map):
    os.system('clear')
    now    = datetime.now(ET)
    status = f'{G}OPEN{X}' if is_market_open() else f'{Y}CLOSED{X}'
    entry_ok = is_entry_time_ok()
    entry_status = '' if entry_ok else f'  {Y}[entry blackout]{X}'

    print(f'{B}{"="*74}{X}')
    print(f'{B}  Live Paper Trader  |  {now.strftime("%Y-%m-%d  %H:%M:%S")} ET  |  {status}{entry_status}{X}')
    print(f'{B}{"="*74}{X}')
    print(f'  Regime: {regime_label}  |  Threshold: {min_entry}  |  '
          f'Next scan: {next_scan_secs // 60}m {next_scan_secs % 60}s  |  '
          f'Last scan: {last_scan_time}  |  Sector cap: {MAX_PER_SECTOR}/sector')

    positions = state['positions']
    closed    = state['closed_trades']

    # ---- sector summary ----
    if positions:
        counts = {}
        for t in positions:
            s = SECTOR_SHORT.get(sector_map.get(t, ''), sector_map.get(t, '?'))
            counts[s] = counts.get(s, 0) + 1
        sector_line = '  '.join(
            f'{s}:{n}{Y}▲{X}' if n >= MAX_PER_SECTOR else f'{s}:{n}'
            for s, n in sorted(counts.items())
        )
        print(f'  Sectors — {sector_line}')

    # ---- open positions ----
    print(f'\n{B}  Open Positions ({len(positions)}){X}')
    if positions:
        print(f'  {"Tkr":<6} {"Sector":<8} {"Entered":<17} {"Entry":>8} {"Now":>8} '
              f'{"Lowest":>8} {"P&L":>8}  {"Stop":>8}  Note')
        print(f'  {"─"*82}')
        for ticker, pos in positions.items():
            price = live_prices.get(ticker, 0.0)
            if price <= 0:
                continue
            entry   = pos['entry_price']
            atr_pct = pos['entry_atr_pct']
            lowest  = pos['lowest_since_entry']
            pnl     = (entry - price) / entry - 2 * SLIPPAGE
            stop    = entry * (1 + ATR_STOP_MULT * atr_pct)
            entered = pos['entry_time'][:16].replace('T', ' ')
            sect    = SECTOR_SHORT.get(sector_map.get(ticker, ''), '?')

            pnl_str = f'{pnl:+.2%}'

            if price > entry * (1 + ATR_STOP_MULT * 0.8 * atr_pct):
                note = f'{R}near stop{X}'
            elif price < entry * (1 - ATR_PROFIT_MULT * 0.8 * atr_pct):
                note = f'{G}near target{X}'
            else:
                note = ''

            print(f'  {ticker:<6} {sect:<8} {entered:<17} ${entry:>7.2f} ${price:>7.2f} '
                  f'${lowest:>7.2f} {pnl_str:>8}  ${stop:>7.2f}  {note}')
    else:
        print('    —')

    # ---- closed trades today ----
    today_str   = date.today().isoformat()
    today_trades = [t for t in closed if t.get('exit_time', '')[:10] == today_str]
    if today_trades:
        print(f'\n{B}  Closed Today ({len(today_trades)}){X}')
        for t in today_trades[-15:]:
            pnl     = t['return']
            pnl_str = f'{pnl:+.2%}'
            col     = G if pnl > 0 else R
            dur     = t.get('duration_mins', '?')
            print(f'  {t["ticker"]:<6}  ${t["entry_price"]:>7.2f} → ${t["exit_price"]:>7.2f}'
                  f'  {col}{pnl_str}{X}  ({t["exit_reason"]}, {dur}m)')

    # ---- all-time summary ----
    if closed:
        returns  = [t['return'] for t in closed]
        wins     = [r for r in returns if r > 0]
        total    = sum(returns)
        col      = G if total >= 0 else R
        wr       = len(wins) / len(returns)
        print(f'\n  All-time  {col}{total:+.2%}{X}  |  '
              f'{len(wins)}W / {len(returns)-len(wins)}L  |  win rate {wr:.0%}')

    # ---- recent log ----
    if log:
        print(f'\n{B}  Recent events{X}')
        for line in log[-6:]:
            print(f'    {line}')

    print(f'\n{B}{"="*70}{X}')
    print('  Ctrl+C to quit')


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(include_sp400=False, headless=False):
    state        = load_state()
    daily_rows   = {}
    live_prices  = {}
    last_scan_ts = 0.0
    last_scan_str = 'pending'
    event_log    = []
    sector_map   = get_sector_map()

    regime       = get_spy_regime_current()
    min_entry    = regime_min_score(regime)
    regime_label = {'bear': 'Bear', 'transition': 'Transition', 'bull': 'Bull'}.get(regime, regime)

    if not headless:
        print('Starting live paper trader — press Ctrl+C to stop.')

    try:
        while True:
            now_ts       = time.time()
            open_tickers = list(state['positions'].keys())

            # ---- 1. fetch live prices + check exits ----
            if open_tickers:
                live_prices.update(get_live_prices(open_tickers))

                for ticker in list(state['positions'].keys()):
                    pos   = state['positions'][ticker]
                    price = live_prices.get(ticker, 0.0)
                    if price <= 0:
                        continue

                    if price < pos['lowest_since_entry']:
                        pos['lowest_since_entry'] = price

                    reason = check_exit(pos, price, daily_rows.get(ticker))
                    if reason:
                        pnl = (pos['entry_price'] - price) / pos['entry_price'] - 2 * SLIPPAGE
                        entry_dt = datetime.fromisoformat(pos['entry_time'])
                        mins = int((datetime.now(ET) - entry_dt).total_seconds() / 60)

                        state['closed_trades'].append({
                            'ticker':        ticker,
                            'entry_price':   pos['entry_price'],
                            'exit_price':    price,
                            'entry_time':    pos['entry_time'],
                            'exit_time':     datetime.now(ET).isoformat(),
                            'return':        pnl,
                            'exit_reason':   reason,
                            'duration_mins': mins,
                        })
                        event_log.append({
                            'type':     'close',
                            'time':     datetime.now(ET).strftime('%H:%M'),
                            'ticker':   ticker,
                            'entry':    round(pos['entry_price'], 2),
                            'exit':     round(price, 2),
                            'pnl':      round(pnl * 100, 3),
                            'reason':   reason,
                            'duration': mins,
                        })
                        del state['positions'][ticker]
                        live_prices.pop(ticker, None)
                        daily_rows.pop(ticker, None)

            # ---- snapshot portfolio value every tick ----
            if state['positions'] and live_prices:
                pnls = [
                    (pos['entry_price'] - live_prices[t]) / pos['entry_price'] * 100
                    for t, pos in state['positions'].items()
                    if live_prices.get(t, 0) > 0
                ]
                if pnls:
                    avg_pnl   = sum(pnls) / len(pnls)
                    portfolio  = round(500 * (1 + avg_pnl / 100), 2)
                    history    = state.get('portfolio_history', [])
                    history.append({
                        'time':  datetime.now(ET).strftime('%m/%d %H:%M'),
                        'value': portfolio,
                        'pct':   round(avg_pnl, 3),
                    })
                    state['portfolio_history'] = history[-500:]

            # ---- 2. rescan universe if due ----
            if now_ts - last_scan_ts >= SCAN_INTERVAL:
                regime       = get_spy_regime_current()
                min_entry    = regime_min_score(regime)
                regime_label = {'bear': 'Bear', 'transition': 'Transition', 'bull': 'Bull'}.get(regime, regime)
                sector_map   = get_sector_map()

                skip       = set(state['positions'].keys())
                candidates = scan_for_entries(min_entry, skip, headless=headless)
                time_str   = datetime.now(ET).strftime('%H:%M')

                if not is_entry_time_ok():
                    event_log.append({'type': 'info', 'time': time_str, 'message': 'Entries blocked — blackout window'})
                else:
                    for c in candidates:
                        ticker = c['ticker']
                        if ticker in skip:
                            continue

                        # Sector concentration filter
                        sect = sector_map.get(ticker, 'Unknown')
                        if sector_count(sect, state['positions'], sector_map) >= MAX_PER_SECTOR:
                            event_log.append({
                                'type':   'skip',
                                'time':   time_str,
                                'ticker': ticker,
                                'reason': f'{SECTOR_SHORT.get(sect, sect)} sector full ({MAX_PER_SECTOR}/{MAX_PER_SECTOR})',
                            })
                            continue

                        if is_squeeze_risk(ticker):
                            continue
                        if near_earnings(ticker):
                            continue

                        latest  = c['latest']
                        price   = live_prices.get(ticker) or float(latest['Close'])
                        if price <= 0:
                            continue
                        atr_pct = float(latest['ATR']) / price

                        state['positions'][ticker] = {
                            'entry_price':        price,
                            'entry_time':         datetime.now(ET).isoformat(),
                            'entry_atr_pct':      atr_pct,
                            'lowest_since_entry': price,
                            'entry_score':        c['score'],
                        }
                        daily_rows[ticker] = latest
                        live_prices[ticker] = price
                        skip.add(ticker)
                        event_log.append({
                            'type':   'enter',
                            'time':   time_str,
                            'ticker': ticker,
                            'price':  round(price, 2),
                            'score':  c['score'],
                            'sector': SECTOR_SHORT.get(sect, sect),
                        })

                # refresh daily rows for existing positions not just scanned
                stale = [t for t in state['positions'] if t not in daily_rows]
                if stale:
                    daily_rows.update(refresh_daily_rows(stale))

                last_scan_ts  = now_ts
                last_scan_str = datetime.now(ET).strftime('%H:%M')

            # ---- 3. persist state (always) + draw dashboard (terminal only) ----
            state['event_log']    = event_log[-30:]
            state['trader_meta']  = {
                'regime':       regime_label,
                'min_entry':    min_entry,
                'last_scan':    last_scan_str,
                'market_open':  is_market_open(),
                'next_scan_in': max(0, int(SCAN_INTERVAL - (time.time() - last_scan_ts))),
            }
            save_state(state)

            if not headless:
                next_scan_in = max(0, int(SCAN_INTERVAL - (time.time() - last_scan_ts)))
                draw_dashboard(state, daily_rows, live_prices, regime_label,
                               min_entry, next_scan_in, last_scan_str, event_log,
                               sector_map)
                if not is_market_open():
                    secs = time_to_open()
                    print(f'  Market closed. Next open in {secs // 3600}h {(secs % 3600) // 60}m.')

            time.sleep(PRICE_INTERVAL)

    except KeyboardInterrupt:
        save_state(state)
        if not headless:
            print('\n\nStopped. State saved to', STATE_FILE)
    except Exception as e:
        save_state(state)
        if not headless:
            print(f'\nTrader error: {e}')


if __name__ == '__main__':
    run(include_sp400='--sp400' in sys.argv)
