import yfinance as yf
import pandas as pd

class Stock:
    def __init__(
        self,
        ticker: str,
        price: float,
        score: int,
        rating: str,
        rsi: float,
        macd: float,
        signal: float,
        ma50: float,
        ma200: float,
        recent_return: float
    ):
        self.ticker = ticker
        self.price = price
        self.score = score
        self.rating = rating
        self.rsi = rsi
        self.macd = macd
        self.signal = signal
        self.ma50 = ma50
        self.ma200 = ma200
        self.recent_return = recent_return

    def __repr__(self):
        return (
            f'{self.ticker} | ${self.price:.2f} | '
            f'Score: {self.score}/5 | {self.rating} | '
            f'RSI: {self.rsi:.2f} | '
            f'Return: {self.recent_return:.2%}'
        )