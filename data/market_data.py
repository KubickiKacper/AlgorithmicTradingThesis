import pandas as pd
import yfinance as yf
from utils import compute_log_returns

NASDAQ_100 = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK",
    "AEP", "ALNY", "AMAT", "AMD", "AMGN", "AMZN",
    "APP", "ARM", "ASML", "AVGO", "AXON", "BKNG",
    "BKR", "CCEP", "CDNS", "CEG", "CHTR", "CMCSA",
    "COST", "CPRT", "CRWD", "CSCO", "CSGP", "CSX",
    "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA",
    "EXC", "FANG", "FAST", "FER", "FTNT", "GEHC",
    "GILD", "GOOG", "GOOGL", "HON", "IDXX", "INSM",
    "INTC", "INTU", "ISRG", "KDP", "KHC", "KLAC",
    "LIN", "LRCX", "MAR", "MCHP", "MDLZ", "MELI",
    "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR",
    "MU", "NFLX", "NVDA", "NXPI", "ODFL", "ORLY",
    "PANW", "PAYX", "PCAR", "PDD", "PEP", "PLTR",
    "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX",
    "SHOP", "SNPS", "STX", "TEAM", "TMUS", "TRI",
    "TSLA", "TTWO", "TXN", "VRSK", "VRTX", "WBD",
    "WDAY", "WDC", "WMT", "XEL", "ZS"
]


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.rename(columns=str.lower)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def get_market_data(ticker: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        interval=interval,
    )
    return _normalize_df(df)


def get_market_data_with_fallback(ticker: str, start_date: str, end_date: str, interval: str):
    requested_start = pd.to_datetime(start_date)
    requested_end = pd.to_datetime(end_date)

    df = get_market_data(ticker, start_date, end_date, interval)
    if not df.empty:
        return df, df.index.min()

    full = yf.download(ticker, period="max", interval=interval)
    full = _normalize_df(full)
    if full.empty:
        return full, None

    earliest = full.index.min()
    adj_start = max(requested_start, earliest)
    if adj_start >= requested_end:
        return pd.DataFrame(), earliest

    df = full.loc[adj_start:requested_end]
    if df.empty:
        df = get_market_data(ticker, adj_start.strftime("%Y-%m-%d"), end_date, interval)
    return df, earliest


def prep_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index()
    df = df.rename(columns={"Date": "date", "index": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df["log_return"] = compute_log_returns(df["close"])
    return df.dropna().reset_index(drop=True)
