import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date
from Stock import Stock

MIN_SCORE = 6
ENTRY_SCORE = 8               # confirmed bear: SPY below MA50 AND MA200
ENTRY_SCORE_TRANSITION = 10   # transitional: SPY below MA50 but above MA200
ENTRY_SCORE_BULL_MARKET = 12  # bull market: SPY above MA50 — very high conviction only
EXIT_SCORE = 4
CONFIRMATION_DAYS = 2         # consecutive days score must hold before entry
MIN_HOLD_DAYS = 5             # min trading days before signal-based exits fire

SLIPPAGE = 0.001              # 0.1% per side (0.2% round-trip cost)
ATR_STOP_MULT = 2.5           # stop loss: 2.5 ATR — room to breathe through bear bounces
ATR_PROFIT_MULT = 5.0         # take profit: 5.0 ATR — 2:1 reward/risk vs wider stop
ATR_TRAIL_MULT = 3.0          # trailing stop: 3.0 ATR above lowest
RSI_COVER_THRESHOLD = 30      # cover when RSI drops below 30
COOLDOWN_BARS = 5             # bars to wait after covering before re-entry
SQUEEZE_RATIO_THRESHOLD = 5   # skip if days-to-cover > 5
EARNINGS_BUFFER_DAYS = 5      # skip if within 5 days of earnings

SECTOR_ETFS = {
    'Information Technology': 'XLK',
    'Health Care':            'XLV',
    'Financials':             'XLF',
    'Consumer Discretionary': 'XLY',
    'Consumer Staples':       'XLP',
    'Communication Services': 'XLC',
    'Industrials':            'XLI',
    'Energy':                 'XLE',
    'Utilities':              'XLU',
    'Real Estate':            'XLRE',
    'Materials':              'XLB',
}


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_atr(data, period=14):
    high, low = data['High'], data['Low']
    prev_close = data['Close'].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


class PortfolioBacktestResult:
    def __init__(self, total_return, trades, wins, losses,
                 max_drawdown=0.0, avg_win=0.0, avg_loss=0.0,
                 sharpe=0.0, avg_hold_days=0.0, yearly=None):
        self.total_return  = total_return
        self.trades        = trades
        self.wins          = wins
        self.losses        = losses
        self.max_drawdown  = max_drawdown
        self.avg_win       = avg_win
        self.avg_loss      = avg_loss
        self.sharpe        = sharpe
        self.avg_hold_days = avg_hold_days
        self.yearly        = yearly or {}

    @property
    def win_rate(self):
        return self.wins / self.trades if self.trades > 0 else 0.0

    def __repr__(self):
        lines = [
            f'\nPortfolio Backtest (sector-capped, regime-filtered, equity curve)',
            f'  {"─"*58}',
            f'  {"Year":<6} {"Trades":>7} {"Win%":>7} {"Return":>9} {"AvgWin":>8} {"AvgLoss":>9}  Regime',
            f'  {"─"*58}',
        ]
        for yr, y in sorted(self.yearly.items()):
            wr   = y['wins'] / y['trades'] if y['trades'] else 0
            ret  = y['return']
            flag = ' ◀ bear' if y['regime'] == 'bear' else (' ◀ trans' if y['regime'] == 'transition' else '')
            lines.append(
                f'  {yr:<6} {y["trades"]:>7} {wr:>7.1%} {ret:>+9.2%} '
                f'{y["avg_win"]:>+8.2%} {y["avg_loss"]:>+9.2%}{flag}'
            )
        lines += [
            f'  {"─"*58}',
            f'  {"TOTAL":<6} {self.trades:>7} {self.win_rate:>7.1%} {self.total_return:>+9.2%} '
            f'{self.avg_win:>+8.2%} {self.avg_loss:>+9.2%}',
            f'',
            f'  Max drawdown : {self.max_drawdown:.2%}',
            f'  Sharpe       : {self.sharpe:.2f}',
            f'  Avg hold     : {self.avg_hold_days:.1f} days',
        ]
        return '\n'.join(lines)


class BacktestResult:
    def __init__(self, ticker, total_return, trades, wins, losses,
                 max_drawdown=0.0, avg_win=0.0, avg_loss=0.0, sharpe=0.0):
        self.ticker = ticker
        self.total_return = total_return
        self.trades = trades
        self.wins = wins
        self.losses = losses
        self.max_drawdown = max_drawdown
        self.avg_win = avg_win
        self.avg_loss = avg_loss
        self.sharpe = sharpe

    @property
    def win_rate(self):
        return self.wins / self.trades if self.trades > 0 else 0.0

    def __repr__(self):
        return (
            f'{self.ticker} | '
            f'Return: {self.total_return:.2%} | '
            f'Trades: {self.trades} | '
            f'Win Rate: {self.win_rate:.1%} | '
            f'Avg Win: {self.avg_win:.2%} | '
            f'Avg Loss: {self.avg_loss:.2%} | '
            f'Max Drawdown: {self.max_drawdown:.2%} | '
            f'Sharpe: {self.sharpe:.2f}'
        )


def add_indicators(stock: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators on a raw OHLCV DataFrame."""
    if stock.empty:
        return pd.DataFrame()

    stock = stock.copy()
    stock['Return60'] = stock['Close'] / stock['Close'].shift(60) - 1
    stock['Low10'] = stock['Low'].rolling(10).min().shift(1)
    stock['High20'] = stock['High'].rolling(20).max().shift(1)
    stock['Support20'] = stock['Low'].rolling(20).min().shift(1)
    stock['AvgVolume20'] = stock['Volume'].rolling(20).mean()
    stock['Recent Return'] = stock['Close'] / stock['Close'].shift(20) - 1

    # Shift all signal indicators by 1 to prevent look-ahead bias
    stock['RSI'] = calculate_rsi(stock['Close']).shift(1)

    ema12 = stock['Close'].ewm(span=12).mean()
    ema26 = stock['Close'].ewm(span=26).mean()
    macd_raw = ema12 - ema26
    stock['MACD'] = macd_raw.shift(1)
    stock['Signal'] = macd_raw.ewm(span=9).mean().shift(1)

    stock['MA50'] = stock['Close'].rolling(50).mean()
    stock['MA200'] = stock['Close'].rolling(200).mean()

    bb_mid = stock['Close'].rolling(20).mean()
    bb_std = stock['Close'].rolling(20).std()
    stock['BB_Upper'] = (bb_mid + 2 * bb_std).shift(1)
    stock['BB_Lower'] = (bb_mid - 2 * bb_std).shift(1)
    stock['BB_Mid'] = bb_mid.shift(1)

    stock['ATR'] = calculate_atr(stock).shift(1)

    # Rolling highs for the lower-highs pattern check
    stock['High5']  = stock['High'].rolling(5).max().shift(1)
    stock['High10'] = stock['High'].rolling(10).max().shift(1)
    stock['High20'] = stock['High'].rolling(20).max().shift(1)

    return stock.dropna()


def prepare_stock_data(ticker: str, period: str = '5y') -> pd.DataFrame:
    raw = yf.download(ticker, period=period, interval='1d', auto_adjust=False, progress=False)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return add_indicators(raw)


def get_spy_regime_series(period: str = '5y') -> pd.Series:
    """
    Returns a Series of 'bear' / 'transition' / 'bull' for each trading day.
      bear       — SPY below both MA50 and MA200 (confirmed downtrend)
      transition — SPY below MA50 but above MA200 (pullback in longer uptrend)
      bull       — SPY above MA50
    """
    spy = yf.download('SPY', period=period, interval='1d', auto_adjust=False, progress=False)
    if spy.empty:
        return pd.Series(dtype=str)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    ma50  = spy['Close'].rolling(50).mean()
    ma200 = spy['Close'].rolling(200).mean()
    regime = pd.Series('bull', index=spy.index)
    regime[spy['Close'] < ma50] = 'transition'
    regime[(spy['Close'] < ma50) & (spy['Close'] < ma200)] = 'bear'
    return regime.rename('Regime')


def get_spy_regime_current() -> str:
    regime = get_spy_regime_series(period='1y')
    return str(regime.iloc[-1]) if not regime.empty else 'bull'


def regime_min_score(regime: str) -> int:
    return {
        'bear':       ENTRY_SCORE,
        'transition': ENTRY_SCORE_TRANSITION,
        'bull':       ENTRY_SCORE_BULL_MARKET,
    }.get(regime, ENTRY_SCORE_BULL_MARKET)


def get_next_earnings(ticker: str):
    try:
        cal = yf.Ticker(ticker).calendar
        if cal is None:
            return None
        if isinstance(cal, pd.DataFrame):
            if 'Earnings Date' in cal.index:
                return pd.Timestamp(cal.loc['Earnings Date'].iloc[0]).date()
        elif isinstance(cal, dict):
            dates = cal.get('Earnings Date', [])
            if dates:
                return pd.Timestamp(dates[0]).date()
    except Exception:
        pass
    return None


def is_squeeze_risk(ticker: str) -> bool:
    try:
        info = yf.Ticker(ticker).info
        return float(info.get('shortRatio') or 0) > SQUEEZE_RATIO_THRESHOLD
    except Exception:
        return False


def near_earnings(ticker: str) -> bool:
    earnings_date = get_next_earnings(ticker)
    if earnings_date is None:
        return False
    return abs((earnings_date - date.today()).days) <= EARNINGS_BUFFER_DAYS


def get_short_score(row, sector_return_20d=None):
    score = 0

    # Hard disqualifiers
    if row['Close'] > row['High20'] * 0.97:
        return 0
    if row['Return60'] > 0.20:
        return 0

    # Breakdown signals
    if row['Close'] < row['Low10']:
        score += 2
    if row['Close'] < row['Support20']:
        score += 2

    # Volume confirms on a down day (up-day volume is bullish, not bearish)
    if row['Volume'] > row['AvgVolume20'] * 1.5 and row['Close'] < row['Open']:
        score += 2

    # RSI: tightened to 40-55 — bearish momentum without being already oversold
    # Below 40 means the stock already fell hard and is more likely to bounce
    if 40 < row['RSI'] < 55:
        score += 2

    # MACD bearish
    if row['MACD'] < row['Signal']:
        score += 1
    if row['MACD'] < 0:
        score += 1

    # Recent trend down
    if row['Recent Return'] < 0:
        score += 1

    # Death cross
    if row['MA50'] < row['MA200']:
        score += 1

    # Price below BB midline
    if row['Close'] < row['BB_Mid']:
        score += 1

    # Consecutive lower highs — structural downtrend, not a one-day move
    if row['High5'] < row['High10'] < row['High20']:
        score += 2

    # Relative weakness vs sector ETF — stock lagging its own sector
    if sector_return_20d is not None and row['Recent Return'] < sector_return_20d - 0.02:
        score += 2

    return score


def has_confirmation(df: pd.DataFrame, dt, min_score: int, days: int = CONFIRMATION_DAYS) -> bool:
    """Return True if the last `days` rows up to and including `dt` all score >= min_score."""
    try:
        idx = df.index.get_loc(dt)
        if idx < days - 1:
            return False
        for i in range(days):
            if get_short_score(df.iloc[idx - i]) < min_score:
                return False
        return True
    except Exception:
        return False


def backtest_short_strategy(ticker: str, spy_regime: pd.Series = None):
    stock = prepare_stock_data(ticker, period='5y')

    if stock.empty:
        return BacktestResult(ticker, 0, 0, 0, 0)

    # Align per-bar SPY regime with stock dates
    if spy_regime is not None and not spy_regime.empty:
        stock = stock.join(spy_regime, how='left')
        stock['Regime'] = stock['Regime'].ffill().fillna('bull')
    else:
        stock['Regime'] = 'bear'

    in_position = False
    entry_price = 0.0
    entry_atr_pct = 0.02
    lowest_since_entry = float('inf')
    bars_held = 0
    cooldown = 0

    total_return = 0.0
    running_return = 0.0
    peak_return = 0.0
    max_drawdown = 0.0

    trades = 0
    wins = 0
    losses = 0
    win_returns = []
    loss_returns = []
    all_returns = []

    for _, row in stock.iterrows():
        score = get_short_score(row)
        current_price = float(row['Close'])
        current_rsi = float(row['RSI'])
        min_score = regime_min_score(str(row['Regime']))

        if cooldown > 0:
            cooldown -= 1

        if not in_position and score >= min_score and cooldown == 0:
            in_position = True
            entry_price = current_price
            atr = float(row['ATR'])
            entry_atr_pct = (atr / current_price) if current_price > 0 else 0.02
            lowest_since_entry = current_price
            bars_held = 0
            continue

        if in_position:
            bars_held += 1
            if current_price < lowest_since_entry:
                lowest_since_entry = current_price

            stop_loss_hit    = current_price > entry_price * (1 + ATR_STOP_MULT * entry_atr_pct)
            take_profit_hit  = current_price < entry_price * (1 - ATR_PROFIT_MULT * entry_atr_pct)
            trailing_stop_hit = current_price > lowest_since_entry * (1 + ATR_TRAIL_MULT * entry_atr_pct)
            # Signal-based exits only after minimum hold — avoids premature exits on noise
            rsi_bounce_risk  = bars_held >= MIN_HOLD_DAYS and current_rsi < RSI_COVER_THRESHOLD
            signal_weakened  = bars_held >= MIN_HOLD_DAYS and score < EXIT_SCORE

            if stop_loss_hit or take_profit_hit or trailing_stop_hit or rsi_bounce_risk or signal_weakened:
                raw_return = (entry_price - current_price) / entry_price
                trade_return = raw_return - 2 * SLIPPAGE
                total_return += trade_return
                running_return += trade_return
                all_returns.append(trade_return)
                trades += 1
                cooldown = COOLDOWN_BARS

                if running_return > peak_return:
                    peak_return = running_return
                drawdown = peak_return - running_return
                if drawdown > max_drawdown:
                    max_drawdown = drawdown

                if trade_return > 0:
                    wins += 1
                    win_returns.append(trade_return)
                else:
                    losses += 1
                    loss_returns.append(trade_return)

                in_position = False
                lowest_since_entry = float('inf')

    if in_position:
        final_price = float(stock['Close'].iloc[-1])
        raw_return = (entry_price - final_price) / entry_price
        trade_return = raw_return - 2 * SLIPPAGE
        total_return += trade_return
        all_returns.append(trade_return)
        trades += 1
        if trade_return > 0:
            wins += 1
            win_returns.append(trade_return)
        else:
            losses += 1
            loss_returns.append(trade_return)

    avg_win = sum(win_returns) / len(win_returns) if win_returns else 0.0
    avg_loss = sum(loss_returns) / len(loss_returns) if loss_returns else 0.0

    if len(all_returns) >= 2:
        r = np.array(all_returns)
        sharpe = float((r.mean() / r.std()) * np.sqrt(252)) if r.std() > 0 else 0.0
    else:
        sharpe = 0.0

    return BacktestResult(ticker, total_return, trades, wins, losses, max_drawdown, avg_win, avg_loss, sharpe)


def backtest_many(tickers):
    spy_regime = get_spy_regime_series(period='5y')
    results = [backtest_short_strategy(t, spy_regime) for t in tickers]
    results.sort(key=lambda r: r.total_return, reverse=True)
    return results


def short_indicator(tickers: list[str]) -> list[Stock]:
    results = []

    regime = get_spy_regime_current()
    min_entry = regime_min_score(regime)
    regime_labels = {'bear': 'Bear (SPY < MA50 & MA200)', 'transition': 'Transition (SPY < MA50)', 'bull': 'Bull (SPY > MA50)'}
    print(f'Market regime: {regime_labels.get(regime, regime)} — requiring score >= {min_entry}')

    for ticker in tickers:
        if is_squeeze_risk(ticker):
            print(f'Skipping {ticker}: high short squeeze risk')
            continue

        if near_earnings(ticker):
            print(f'Skipping {ticker}: within {EARNINGS_BUFFER_DAYS} days of earnings')
            continue

        stock = prepare_stock_data(ticker, period='1y')

        if stock.empty:
            print(f'Skipping {ticker}: no data found')
            continue

        latest = stock.iloc[-1]
        score = get_short_score(latest)

        if score >= min_entry + 2:
            rating = 'Strong Short'
        elif score >= min_entry:
            rating = 'Possible Short'
        else:
            rating = 'No Signal'

        if score < min_entry:
            continue

        results.append(
            Stock(
                ticker=ticker,
                price=float(latest['Close']),
                score=score,
                rating=rating,
                rsi=float(latest['RSI']),
                macd=float(latest['MACD']),
                signal=float(latest['Signal']),
                ma50=float(latest['MA50']),
                ma200=float(latest['MA200']),
                recent_return=float(latest['Recent Return']),
            )
        )

    return results


def get_option_score(ticker: str):
    stock = yf.Ticker(ticker)

    try:
        expirations = stock.options

        if len(expirations) == 0:
            return 0

        # Skip front month (often illiquid); use second nearest expiration
        expiry = expirations[1] if len(expirations) > 1 else expirations[0]
        chain = stock.option_chain(expiry)
        calls = chain.calls
        puts = chain.puts

        put_oi = puts['openInterest'].sum()
        call_oi = calls['openInterest'].sum()
        put_vol = puts['volume'].sum()
        call_vol = calls['volume'].sum()
        avg_put_iv = puts['impliedVolatility'].mean()

        score = 0
        if put_oi > call_oi:
            score += 1
        if put_vol > call_vol:
            score += 1
        if avg_put_iv > 0.60:
            score += 1

        return score

    except Exception:
        return 0


def load_portfolio_data(tickers: list, period: str = '5y') -> dict:
    """Batch-download and process OHLCV data for all tickers. Returns {ticker: df}."""
    all_data = {}
    chunk_size = 100
    total = len(tickers)

    for i in range(0, total, chunk_size):
        chunk = tickers[i:i + chunk_size]
        print(f'\r  Loading data {min(i + chunk_size, total)}/{total}...', end='', flush=True)
        try:
            raw = yf.download(
                chunk, period=period, interval='1d',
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

                # Normalise index to tz-naive so dates align across tickers
                if hasattr(df.index, 'tz') and df.index.tz is not None:
                    df.index = df.index.tz_localize(None)

                df = add_indicators(df)
                if not df.empty:
                    all_data[ticker] = df
            except Exception:
                continue

    print(f'\r  Loaded {len(all_data)}/{total} tickers.          ')
    return all_data


def portfolio_backtest(tickers: list, period: str = '5y', max_positions: int = 10,
                       max_per_sector: int = 2, sector_map: dict = None) -> PortfolioBacktestResult:
    """
    Simulate the full strategy as a portfolio, not ticker-by-ticker.

    Applies the same rules as live_trader:
      - Hard cap on concurrent positions (max_positions)
      - Sector concentration cap (max_per_sector per GICS sector)
      - Market regime filter (SPY vs MA50) per calendar day
      - ATR-based stops, slippage, cooldown after exit

    Return is computed as an equity curve (compounding), not an additive sum,
    so the percentage shown is what $1 of capital would have become.
    """
    if sector_map is None:
        sector_map = {}

    position_size = 1.0 / max_positions   # fraction of portfolio per position

    print('Fetching SPY regime...')
    spy_regime = get_spy_regime_series(period)
    if spy_regime.index.tz is not None:
        spy_regime.index = spy_regime.index.tz_localize(None)
    spy_dict  = {dt: str(v) for dt, v in spy_regime.items()}
    spy_dates = sorted(spy_dict.keys())

    print('Loading sector ETF data...')
    sector_etf_returns = {}   # etf_ticker -> {date: 20d_return}
    for etf in set(SECTOR_ETFS.values()):
        df = prepare_stock_data(etf, period)
        if not df.empty:
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            sector_etf_returns[etf] = df['Recent Return'].to_dict()

    print(f'Loading data for {len(tickers)} tickers...')
    all_data = load_portfolio_data(tickers, period)
    if not all_data:
        print('No data loaded — aborting.')
        return PortfolioBacktestResult(0, 0, 0, 0)

    positions     = {}   # ticker -> {entry_price, entry_date, atr_pct, lowest}
    cooldowns     = {}   # ticker -> bars remaining
    closed_trades = []

    # Equity curve: starts at 1.0, compounds each closed trade
    equity      = 1.0
    peak_equity = 1.0
    max_dd      = 0.0

    print('Running simulation...')
    for dt in spy_dates:
        regime    = spy_dict.get(dt, 'bull')
        min_score = regime_min_score(regime)

        # Decrement cooldowns
        for t in list(cooldowns):
            cooldowns[t] -= 1
            if cooldowns[t] <= 0:
                del cooldowns[t]

        # ---- check exits ----
        for ticker in list(positions):
            df = all_data.get(ticker)
            if df is None or dt not in df.index:
                continue
            row   = df.loc[dt]
            price = float(row['Close'])
            pos   = positions[ticker]

            if price < pos['lowest']:
                pos['lowest'] = price

            entry     = pos['entry_price']
            atr       = pos['atr_pct']
            held_days = (dt - pos['entry_date']).days
            reason = None
            if price > entry * (1 + ATR_STOP_MULT * atr):
                reason = 'stop_loss'
            elif price < entry * (1 - ATR_PROFIT_MULT * atr):
                reason = 'take_profit'
            elif price > pos['lowest'] * (1 + ATR_TRAIL_MULT * atr):
                reason = 'trailing_stop'
            # Signal-based exits only after minimum hold
            elif held_days >= MIN_HOLD_DAYS and float(row['RSI']) < RSI_COVER_THRESHOLD:
                reason = 'rsi_bounce'
            elif held_days >= MIN_HOLD_DAYS and get_short_score(row) < EXIT_SCORE:
                reason = 'signal_weakened'

            if reason:
                trade_ret = (entry - price) / entry - 2 * SLIPPAGE
                held      = (dt - pos['entry_date']).days
                closed_trades.append({'return': trade_ret, 'held_days': held, 'year': dt.year})

                # Compound the position-sized return into the equity curve
                equity     *= (1 + position_size * trade_ret)
                peak_equity = max(peak_equity, equity)
                max_dd      = max(max_dd, 1 - equity / peak_equity)

                del positions[ticker]
                cooldowns[ticker] = COOLDOWN_BARS

        # ---- find entry candidates ----
        # Skip if portfolio is already at max capacity
        if len(positions) >= max_positions:
            continue

        sect_counts = {}
        for t in positions:
            s = sector_map.get(t, 'Unknown')
            sect_counts[s] = sect_counts.get(s, 0) + 1

        candidates = []
        for ticker, df in all_data.items():
            if ticker in positions or ticker in cooldowns:
                continue
            if dt not in df.index:
                continue
            # Sector-relative weakness
            sect = sector_map.get(ticker, 'Unknown')
            etf  = SECTOR_ETFS.get(sect)
            sector_ret = sector_etf_returns.get(etf, {}).get(dt) if etf else None
            score = get_short_score(df.loc[dt], sector_return_20d=sector_ret)
            if score >= min_score and has_confirmation(df, dt, min_score):
                candidates.append((score, ticker))

        # Enter highest-scoring candidates first, respecting both caps
        for score, ticker in sorted(candidates, reverse=True):
            if len(positions) >= max_positions:
                break
            sect = sector_map.get(ticker, 'Unknown')
            if sect != 'Unknown' and sect_counts.get(sect, 0) >= max_per_sector:
                continue
            row     = all_data[ticker].loc[dt]
            price   = float(row['Close'])
            atr_pct = float(row['ATR']) / price if price > 0 else 0.02
            positions[ticker] = {
                'entry_price': price,
                'entry_date':  dt,
                'atr_pct':     atr_pct,
                'lowest':      price,
            }
            sect_counts[sect] = sect_counts.get(sect, 0) + 1

    # Close remaining open positions at last available price
    last_year = spy_dates[-1].year if spy_dates else 0
    for ticker, pos in positions.items():
        df = all_data.get(ticker)
        if df is not None and not df.empty:
            price     = float(df['Close'].iloc[-1])
            trade_ret = (pos['entry_price'] - price) / pos['entry_price'] - 2 * SLIPPAGE
            closed_trades.append({'return': trade_ret, 'held_days': 0, 'year': last_year})
            equity *= (1 + position_size * trade_ret)

    if not closed_trades:
        print('No trades were made.')
        return PortfolioBacktestResult(0, 0, 0, 0)

    returns  = [t['return'] for t in closed_trades]
    wins     = [r for r in returns if r > 0]
    losses   = [r for r in returns if r <= 0]
    avg_win  = sum(wins)   / len(wins)   if wins   else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    avg_hold = sum(t['held_days'] for t in closed_trades) / len(closed_trades)

    r      = np.array(returns)
    sharpe = float((r.mean() / r.std()) * np.sqrt(252 / max(avg_hold, 1))) \
             if len(r) >= 2 and r.std() > 0 else 0.0

    # Per-year breakdown
    # Dominant regime per year = most common regime across that year's trading days
    year_regime_days = {}
    for dt, reg in spy_dict.items():
        yr = dt.year
        if yr not in year_regime_days:
            year_regime_days[yr] = {}
        year_regime_days[yr][reg] = year_regime_days[yr].get(reg, 0) + 1

    yearly = {}
    for trade in closed_trades:
        yr = trade['year']
        if yr not in yearly:
            yearly[yr] = {'trades': 0, 'wins': 0, 'losses': 0,
                          'returns': [], 'equity': 1.0}
        yearly[yr]['trades'] += 1
        yearly[yr]['returns'].append(trade['return'])
        yearly[yr]['equity'] *= (1 + position_size * trade['return'])
        if trade['return'] > 0:
            yearly[yr]['wins'] += 1
        else:
            yearly[yr]['losses'] += 1

    yearly_summary = {}
    for yr, y in yearly.items():
        yr_wins   = [r for r in y['returns'] if r > 0]
        yr_losses = [r for r in y['returns'] if r <= 0]
        dom_regime = max(year_regime_days.get(yr, {'bull': 1}), key=year_regime_days.get(yr, {'bull': 1}).get)
        yearly_summary[yr] = {
            'trades':   y['trades'],
            'wins':     y['wins'],
            'losses':   y['losses'],
            'return':   y['equity'] - 1.0,
            'avg_win':  sum(yr_wins)   / len(yr_wins)   if yr_wins   else 0.0,
            'avg_loss': sum(yr_losses) / len(yr_losses) if yr_losses else 0.0,
            'regime':   dom_regime,
        }

    return PortfolioBacktestResult(
        total_return  = equity - 1.0,
        trades        = len(closed_trades),
        wins          = len(wins),
        losses        = len(losses),
        max_drawdown  = max_dd,
        avg_win       = avg_win,
        avg_loss      = avg_loss,
        sharpe        = sharpe,
        avg_hold_days = avg_hold,
        yearly        = yearly_summary,
    )


TICKERS = [
    'GME', 'AMC', 'BB',
    'NVDA', 'TSLA', 'PLTR', 'SNOW', 'AMD',
    'AAPL', 'MSFT', 'GOOGL', 'META',
    'JPM', 'BAC', 'GS',
    'XOM', 'CVX', 'FCX',
    'MRNA', 'BNTX', 'PFE',
    'TGT', 'M', 'NKE',
    'F', 'INTC'
]

if __name__ == '__main__':
    signals = short_indicator(TICKERS)
    print('=== Current Short Signals ===')
    for s in signals:
        print(s)

    print('\n=== Portfolio Backtest ===')
    try:
        from universe import get_universe, get_sector_map
        bt_tickers = get_universe()
        bt_sectors = get_sector_map()
        print(f'Universe: {len(bt_tickers)} tickers')
    except Exception:
        bt_tickers = TICKERS
        bt_sectors = {}
        print(f'Universe: {len(bt_tickers)} tickers (fallback list)')

    result = portfolio_backtest(bt_tickers, sector_map=bt_sectors)
    print(result)
