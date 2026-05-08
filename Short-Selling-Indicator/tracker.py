"""
Live short-selling tracker — scans S&P 500 + NASDAQ-100 (~600 tickers).

Usage:
    python tracker.py           # standard run
    python tracker.py --sp400   # also include S&P 400 MidCap (~900 tickers)

Each run:
  1. Fetches live prices + downloads batch data from Yahoo Finance
  2. Scans the full universe for short signals
  3. Enters new positions when score >= threshold
  4. Checks exit conditions on open positions
  5. Prints a P&L dashboard and saves state

State is persisted in positions.json and trade_log.json.
Positions held for MAX_HOLD_DAYS are auto-closed with a performance report.
"""

import json
import sys
from datetime import datetime, date
from pathlib import Path

import yfinance as yf
import pandas as pd

from universe import get_universe
from main import (
    add_indicators,
    prepare_stock_data,
    get_short_score,
    get_spy_regime_current,
    is_squeeze_risk,
    near_earnings,
    ENTRY_SCORE,
    ENTRY_SCORE_BULL_MARKET,
    EXIT_SCORE,
    ATR_STOP_MULT,
    ATR_PROFIT_MULT,
    ATR_TRAIL_MULT,
    RSI_COVER_THRESHOLD,
    SLIPPAGE,
)

POSITIONS_FILE = 'positions.json'
TRADE_LOG_FILE  = 'trade_log.json'
MAX_HOLD_DAYS   = 7
BATCH_SIZE      = 100   # tickers per yfinance batch request


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def load_json(path: str, default):
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return default


def save_json(path: str, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Live price
# ---------------------------------------------------------------------------

def get_live_price(ticker: str) -> float:
    try:
        return float(yf.Ticker(ticker).fast_info.last_price or 0)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Batch universe scan
# ---------------------------------------------------------------------------

def scan_universe(tickers: list[str], min_score: int, skip: set[str]) -> list[dict]:
    """
    Batch-download 1 year of daily data for all tickers, compute indicators,
    and return candidates with score >= min_score.

    Uses yfinance group_by='ticker' so one HTTP session covers BATCH_SIZE stocks.
    """
    candidates = []
    total = len(tickers)

    for i in range(0, total, BATCH_SIZE):
        chunk = tickers[i : i + BATCH_SIZE]
        pct   = min(i + BATCH_SIZE, total)
        sys.stdout.write(f'\r  Scanning {pct}/{total} tickers...')
        sys.stdout.flush()

        try:
            raw = yf.download(
                chunk,
                period='1y',
                interval='1d',
                auto_adjust=False,
                progress=False,
                group_by='ticker',
                threads=True,
            )
        except Exception:
            continue

        if raw.empty:
            continue

        for ticker in chunk:
            if ticker in skip:
                continue
            try:
                # Extract per-ticker slice from the multi-ticker download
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
                score  = get_short_score(latest)
                if score >= min_score:
                    candidates.append({'ticker': ticker, 'score': score, 'latest': latest})

            except Exception:
                continue

    sys.stdout.write('\r' + ' ' * 50 + '\r')  # clear progress line
    sys.stdout.flush()
    return candidates


# ---------------------------------------------------------------------------
# Position management
# ---------------------------------------------------------------------------

def check_exit(pos: dict, current_price: float, latest_row):
    entry   = pos['entry_price']
    atr_pct = pos['entry_atr_pct']
    lowest  = pos['lowest_since_entry']
    days    = (date.today() - date.fromisoformat(pos['entry_date'])).days

    if current_price > entry * (1 + ATR_STOP_MULT * atr_pct):
        return 'stop_loss'
    if current_price < entry * (1 - ATR_PROFIT_MULT * atr_pct):
        return 'take_profit'
    if current_price > lowest * (1 + ATR_TRAIL_MULT * atr_pct):
        return 'trailing_stop'
    if days >= MAX_HOLD_DAYS:
        return f'{MAX_HOLD_DAYS}d_expiry'
    if latest_row is not None:
        if float(latest_row['RSI']) < RSI_COVER_THRESHOLD:
            return 'rsi_bounce'
        if get_short_score(latest_row) < EXIT_SCORE:
            return 'signal_weakened'
    return None


def position_note(pos: dict, current_price: float) -> str:
    entry   = pos['entry_price']
    atr_pct = pos['entry_atr_pct']
    if current_price > entry * (1 + ATR_STOP_MULT * 0.75 * atr_pct):
        return '⚠ near stop'
    if current_price < entry * (1 - ATR_PROFIT_MULT * 0.75 * atr_pct):
        return '✓ near target'
    return ''


def trade_pnl(entry: float, current: float) -> float:
    return (entry - current) / entry - 2 * SLIPPAGE


# ---------------------------------------------------------------------------
# Cumulative summary
# ---------------------------------------------------------------------------

def print_summary(trade_log: list):
    if not trade_log:
        return
    returns  = [t['return'] for t in trade_log]
    wins     = [r for r in returns if r > 0]
    losses   = [r for r in returns if r <= 0]
    avg_win  = sum(wins)   / len(wins)   if wins   else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    print(f'  Closed trades : {len(returns)}  ({len(wins)}W / {len(losses)}L)')
    print(f'  Win rate      : {len(wins)/len(returns):.1%}')
    print(f'  Total return  : {sum(returns):+.2%}')
    print(f'  Avg win       : {avg_win:+.2%}   Avg loss: {avg_loss:+.2%}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(include_sp400: bool = False):
    print(f'\n{"="*64}')
    print(f'  Short Tracker  |  {datetime.now().strftime("%Y-%m-%d  %H:%M")}')
    print(f'{"="*64}')

    # Market regime
    bearish_market = get_spy_regime_current()
    min_entry      = ENTRY_SCORE if bearish_market else ENTRY_SCORE_BULL_MARKET
    regime_label   = 'Bearish' if bearish_market else 'Bullish'
    print(f'  Market regime : {regime_label} (SPY vs MA50) — entry threshold: {min_entry}\n')

    positions = load_json(POSITIONS_FILE, {})
    trade_log = load_json(TRADE_LOG_FILE, [])
    closed_this_run: list[dict] = []

    # ---- 1. Update open positions ----------------------------------------
    if positions:
        print('Open positions:')
        print(f'  {"Ticker":<7} {"Entered":<12} {"Entry":>8} {"Now":>8} {"Lowest":>8} {"P&L":>8} {"Days":>5}  Note')
        print(f'  {"-"*68}')

        to_close: list[str] = []
        for ticker, pos in positions.items():
            live = get_live_price(ticker)
            if live <= 0:
                print(f'  {ticker:<7} (price unavailable)')
                continue

            pos['lowest_since_entry'] = min(pos['lowest_since_entry'], live)
            days = (date.today() - date.fromisoformat(pos['entry_date'])).days

            stock = prepare_stock_data(ticker, period='6mo')
            latest = stock.iloc[-1] if not stock.empty else None

            reason = check_exit(pos, live, latest)
            note   = f'EXIT → {reason}' if reason else position_note(pos, live)
            pnl    = trade_pnl(pos['entry_price'], live)

            print(f'  {ticker:<7} {pos["entry_date"]:<12} '
                  f'${pos["entry_price"]:>7.2f} ${live:>7.2f} '
                  f'${pos["lowest_since_entry"]:>7.2f} '
                  f'{pnl:>+8.2%} {days:>5}  {note}')

            if reason:
                trade_return = trade_pnl(pos['entry_price'], live)
                record = {
                    'ticker':      ticker,
                    'entry_date':  pos['entry_date'],
                    'exit_date':   date.today().isoformat(),
                    'entry_price': pos['entry_price'],
                    'exit_price':  live,
                    'return':      trade_return,
                    'days_held':   days,
                    'exit_reason': reason,
                }
                trade_log.append(record)
                closed_this_run.append(record)
                to_close.append(ticker)

        for ticker in to_close:
            del positions[ticker]
    else:
        print('  No open positions.')

    if closed_this_run:
        print(f'\nClosed this run:')
        for t in closed_this_run:
            print(f'  {t["ticker"]:<7} ${t["entry_price"]:.2f} → ${t["exit_price"]:.2f}  '
                  f'{t["return"]:+.2%}  ({t["exit_reason"]}, {t["days_held"]}d)')

    # ---- 2. Scan full universe for new entries ---------------------------
    print(f'\nBuilding ticker universe...')
    universe = get_universe(include_sp400=include_sp400)

    already_open = set(positions.keys())
    print(f'Scanning for short signals (skipping {len(already_open)} open positions)...')

    candidates = scan_universe(universe, min_score=min_entry, skip=already_open)
    candidates.sort(key=lambda c: c['score'], reverse=True)

    new_entries: list[str] = []
    if candidates:
        print(f'Found {len(candidates)} candidate(s) — running filters...')
        for c in candidates:
            ticker = c['ticker']
            if ticker in already_open:
                continue
            if is_squeeze_risk(ticker):
                print(f'  Skip {ticker}: high squeeze risk')
                continue
            if near_earnings(ticker):
                print(f'  Skip {ticker}: near earnings')
                continue

            latest  = c['latest']
            score   = c['score']
            live    = get_live_price(ticker)
            if live <= 0:
                live = float(latest['Close'])

            atr_pct = float(latest['ATR']) / live if live > 0 else 0.02
            rating  = 'Strong Short' if score >= min_entry + 2 else 'Possible Short'
            rsi     = float(latest['RSI'])

            print(f'  ENTER {ticker:<7} ${live:.2f}  score={score}  {rating}  RSI={rsi:.1f}  ATR={atr_pct:.1%}')

            positions[ticker] = {
                'entry_price':        live,
                'entry_date':         date.today().isoformat(),
                'entry_atr_pct':      atr_pct,
                'lowest_since_entry': live,
                'entry_score':        score,
            }
            new_entries.append(ticker)
            already_open.add(ticker)
    else:
        print('  No new signals found.')

    # ---- 3. Cumulative summary -------------------------------------------
    if trade_log:
        print(f'\nCumulative performance ({len(trade_log)} closed trades):')
        print_summary(trade_log)

    # ---- 4. Persist ---------------------------------------------------------
    save_json(POSITIONS_FILE, positions)
    save_json(TRADE_LOG_FILE, trade_log)
    print(f'\n  Saved → {POSITIONS_FILE}, {TRADE_LOG_FILE}')
    print(f'{"="*64}\n')


if __name__ == '__main__':
    include_sp400 = '--sp400' in sys.argv
    run(include_sp400=include_sp400)
