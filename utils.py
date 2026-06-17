import numpy as np
import random
import zlib
import torch


def compute_log_returns(close):
    return np.log(close / close.shift(1))


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ticker_seed(base_seed: int, ticker: str) -> int:
    return (base_seed + zlib.crc32(ticker.encode("utf-8"))) % (2 ** 31 - 1)


def split_train_validation(df, validation_ratio: float):
    if df.empty:
        return df.copy(), df.copy()
    split_idx = int(len(df) * (1 - validation_ratio))
    split_idx = min(max(split_idx, 1), len(df) - 1)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()
    return train_df, val_df


def has_active_position(result):
    positions = np.asarray(result.get("positions", []))
    return positions.size > 0 and np.any(positions != 0)


def trade_count(result) -> int:
    positions = np.asarray(result.get("positions", []))
    if positions.size < 2:
        return 0
    return int(np.sum(positions[1:] != positions[:-1]))


def svm_quantile_params(model, data, lookback, long_q=0.6, short_q=0.4, allow_short=False):
    returns = data["log_return"].values
    probs = []
    for i in range(lookback, len(returns)):
        window = returns[i - lookback:i].astype(np.float32)
        proba = model.predict_proba(window.reshape(1, -1))[0][1]
        probs.append(proba)
    if not probs:
        long_thr = 0.5
        short_thr = 0.5
    else:
        probs = np.asarray(probs)
        long_thr = float(np.quantile(probs, long_q))
        short_thr = float(np.quantile(probs, short_q))
        if short_thr > long_thr:
            short_thr = long_thr
    if not allow_short:
        short_thr = min(short_thr, long_thr)
    exit_long = max(long_thr - 0.01, 0.0)
    exit_short = min(short_thr + 0.01, 1.0)
    return {
        "long_threshold": long_thr,
        "short_threshold": short_thr,
        "exit_long_threshold": exit_long,
        "exit_short_threshold": exit_short,
        "max_holding_bars": 6,
        "cooldown_bars": 0,
        "allow_short": allow_short,
    }


def lstm_quantile_threshold(model, data, lookback, q=0.6):
    preds = []
    for i in range(lookback, len(data)):
        window = data.iloc[i - lookback:i]["log_return"].values
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            preds.append(model(x).item())
    if not preds:
        return 0.0
    thr = float(np.quantile(np.asarray(preds), q))
    return thr - 1e-12

