"""
Ticker universe: S&P 500 + NASDAQ-100 scraped from Wikipedia, cached daily.
Combined unique count is roughly 550-600 tickers.

To widen the universe further, add _fetch_sp400() and _fetch_sp600()
(both on Wikipedia) and include them in get_universe().
"""

import io
import json
from datetime import date
from pathlib import Path

import pandas as pd
import requests

_HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; short-sell-scanner/1.0)'}

CACHE_FILE = '.universe_cache.json'

_FALLBACK = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'BRK-B',
    'JPM', 'V', 'UNH', 'XOM', 'LLY', 'JNJ', 'MA', 'PG', 'HD', 'MRK',
    'AVGO', 'CVX', 'ABBV', 'COST', 'PEP', 'KO', 'ADBE', 'WMT', 'CRM',
    'BAC', 'TMO', 'MCD', 'CSCO', 'ACN', 'ABT', 'NFLX', 'LIN', 'DHR',
    'AMD', 'INTC', 'QCOM', 'TXN', 'AMGN', 'PM', 'INTU', 'RTX', 'NEE',
    'HON', 'UPS', 'IBM', 'GS', 'MS', 'BLK', 'C', 'WFC', 'SPGI', 'CAT',
    'PLTR', 'SNOW', 'GME', 'AMC', 'BB', 'MRNA', 'BNTX', 'PFE', 'TGT',
    'NKE', 'F', 'FCX', 'M', 'INTC',
]


def _read_html(url: str):
    html = requests.get(url, headers=_HEADERS, timeout=15).text
    return pd.read_html(io.StringIO(html))


def _fetch_sp500():
    """Returns (tickers, sector_map). Sector from GICS Sector column."""
    df = _read_html('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies')[0]
    clean = df['Symbol'].str.replace(r'\.', '-', regex=True)
    tickers = clean.tolist()
    sectors = dict(zip(clean, df['GICS Sector'])) if 'GICS Sector' in df.columns else {}
    return tickers, sectors


def _fetch_nasdaq100() -> list[str]:
    tables = _read_html('https://en.wikipedia.org/wiki/Nasdaq-100')
    for t in tables:
        for col in ('Ticker', 'Symbol'):
            if col in t.columns:
                return t[col].dropna().str.strip().tolist()
    return []


def _fetch_sp400() -> list[str]:
    df = _read_html('https://en.wikipedia.org/wiki/List_of_S%26P_400_companies')[0]
    col = 'Ticker symbol' if 'Ticker symbol' in df.columns else df.columns[1]
    return df[col].str.replace(r'\.', '-', regex=True).tolist()


def get_universe(include_sp400: bool = False) -> list[str]:
    """
    Return a deduplicated, sorted list of tickers.
    Results are cached for the current calendar day.

    Args:
        include_sp400: also pull S&P 400 MidCap (~900 tickers total).
    """
    cache = Path(CACHE_FILE)
    cache_key = 'sp500_ndx100_sp400' if include_sp400 else 'sp500_ndx100'

    if cache.exists():
        try:
            with open(cache) as f:
                cached = json.load(f)
            if cached.get('date') == date.today().isoformat() and cached.get('key') == cache_key:
                tickers = cached['tickers']
                print(f'Universe: {len(tickers)} tickers (cached from today)')
                return tickers
        except Exception:
            pass

    tickers: set[str] = set()
    fetched: list[str] = []

    sector_map: dict = {}

    # S&P 500 (returns tickers + sectors together)
    try:
        sp500_tickers, sector_map = _fetch_sp500()
        tickers.update(sp500_tickers)
        fetched.append(f'S&P 500: {len(sp500_tickers)}')
    except Exception as e:
        print(f'  Warning: S&P 500 fetch failed ({e}) — skipping')

    # NASDAQ-100
    try:
        ndx = _fetch_nasdaq100()
        tickers.update(ndx)
        fetched.append(f'NASDAQ-100: {len(ndx)}')
    except Exception as e:
        print(f'  Warning: NASDAQ-100 fetch failed ({e}) — skipping')

    if include_sp400:
        try:
            sp400 = _fetch_sp400()
            tickers.update(sp400)
            fetched.append(f'S&P 400: {len(sp400)}')
        except Exception as e:
            print(f'  Warning: S&P 400 fetch failed ({e}) — skipping')

    if not tickers:
        print('  All fetches failed — using fallback list')
        return sorted(_FALLBACK)

    result = sorted(tickers)
    print(f'Universe: {len(result)} tickers  ({", ".join(fetched)})')

    try:
        with open(cache, 'w') as f:
            json.dump({
                'date': date.today().isoformat(),
                'key': cache_key,
                'tickers': result,
                'sectors': sector_map,
            }, f)
    except Exception:
        pass

    return result


def get_sector_map() -> dict:
    """Return {ticker: GICS sector} for S&P 500 tickers. Uses today's cache if available."""
    cache = Path(CACHE_FILE)
    if cache.exists():
        try:
            with open(cache) as f:
                cached = json.load(f)
            if cached.get('date') == date.today().isoformat() and 'sectors' in cached:
                return cached['sectors']
        except Exception:
            pass
    try:
        _, sectors = _fetch_sp500()
        return sectors
    except Exception:
        return {}
