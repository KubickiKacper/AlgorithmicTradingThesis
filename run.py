import numpy as np
import pandas as pd
from pathlib import Path

from data.market_data import get_market_data_with_fallback, NASDAQ_100, prep_df
from utils import (
    svm_quantile_params,
    lstm_quantile_threshold,
    set_global_seed,
    ticker_seed,
    split_train_validation,
    has_active_position,
    trade_count,
)
from experiments.experiment_runner import run_experiment

from strategies.bh_strategy import BuyAndHoldStrategy
from strategies.rsi_strategy import RSIStrategy
from strategies.macd_strategy import MACDStrategy
from strategies.lstm_strategy import LSTMStrategy
from strategies.dqn_strategy import DQNStrategy
from strategies.svm_strategy import SVMStrategy
from strategies.ppo_strategy import PPOStrategy
from strategies.a2c_strategy import A2CStrategy
from experiments.model_training import (
    train_lstm_model,
    train_dqn_model,
    train_svm_trader,
    train_ppo_trader,
    train_a2c_trader
)
from visualization.plots import plot_equity_curves, plot_rsi
ALLOW_SHORT = False
FAST_MODE = False  # set False for full runs
SHOW_SIGNAL_LABELS = True
SIGNAL_LABEL_STRATEGIES = []
SIGNAL_LABEL_OFFSET_BARS = -1
INTERACTIVE_STRATEGY_TOGGLE = True
INTERACTIVE_LABELS_ONLY = True
SIGNAL_LABELS_VISIBLE_DEFAULT = True
SAVE_PLOTS = True
SHOW_PLOTS = True
PLOT_OUTPUT_DIR = Path("outputs/plots")
MARKET_DATA_OUTPUT_DIR = Path("outputs/market_data")
GLOBAL_SEED = 1024
BACKTEST_TICKERS = NASDAQ_100
BACKTEST_START = "2018-01-01"
BACKTEST_END = "2026-01-01"
PRE_BACKTEST_VALIDATION_SPLIT = 0.20
TRAIN_SPLIT = 0.75
VALIDATION_SPLIT = 0.20
LSTM_LOOKBACK = 50 if not FAST_MODE else 30
DQN_LOOKBACK = 20 if not FAST_MODE else 10
SVM_LOOKBACK = 20 if not FAST_MODE else 10
PPO_LOOKBACK = 20 if not FAST_MODE else 10
A2C_LOOKBACK = 20 if not FAST_MODE else 10
MIN_TRAIN_SAMPLES = LSTM_LOOKBACK + 1
MIN_VALIDATION_SAMPLES = MIN_TRAIN_SAMPLES
MIN_TEST_SAMPLES = 2

backtest_data = {}
train_histories = {}
validation_histories = {}
active_tickers = []

set_global_seed(GLOBAL_SEED)
MARKET_DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


for ticker in BACKTEST_TICKERS:
    full_df_raw, earliest = get_market_data_with_fallback(ticker, "1900-01-01", BACKTEST_END, "1d")
    if full_df_raw.empty:
        print(f"Skipping {ticker}: no data available")
        continue
    full_df_raw.reset_index().rename(columns={"Date": "date", "index": "date"}).to_csv(
        MARKET_DATA_OUTPUT_DIR / f"{ticker}.csv",
        index=False
    )

    full_df = prep_df(full_df_raw)
    if len(full_df) < MIN_TRAIN_SAMPLES + 2:
        print(f"Skipping {ticker}: not enough total samples ({len(full_df)})")
        continue
    back_start_ts = pd.to_datetime(BACKTEST_START)
    back_end_ts = pd.to_datetime(BACKTEST_END)

    back_window = full_df[(full_df["date"] >= back_start_ts) & (full_df["date"] <= back_end_ts)].copy()
    pre_window = full_df[full_df["date"] < back_start_ts].copy()
    if (
        len(pre_window) >= (MIN_TRAIN_SAMPLES + MIN_VALIDATION_SAMPLES)
        and len(back_window) >= MIN_TEST_SAMPLES
    ):
        train_df, val_df = split_train_validation(pre_window, PRE_BACKTEST_VALIDATION_SPLIT)
        test_df = back_window
    else:
        if back_window.empty:
            print(f"Skipping {ticker}: no data in backtest window")
            continue
        dev_cut = int(len(back_window) * TRAIN_SPLIT)
        dev_cut = min(max(dev_cut, 2), len(back_window) - 1)
        dev_df = back_window.iloc[:dev_cut].copy()
        test_df = back_window.iloc[dev_cut:].copy()
        train_df, val_df = split_train_validation(dev_df, VALIDATION_SPLIT)

    if len(train_df) < MIN_TRAIN_SAMPLES:
        print(f"Skipping {ticker}: training split too short ({len(train_df)} < {MIN_TRAIN_SAMPLES})")
        continue
    if len(val_df) < MIN_VALIDATION_SAMPLES:
        print(f"Skipping {ticker}: validation split too short ({len(val_df)} < {MIN_VALIDATION_SAMPLES})")
        continue
    if len(test_df) < MIN_TEST_SAMPLES:
        print(f"Skipping {ticker}: test split too short ({len(test_df)})")
        continue

    train_histories[ticker] = train_df.reset_index(drop=True)
    validation_histories[ticker] = val_df.reset_index(drop=True)
    backtest_data[ticker] = test_df.reset_index(drop=True)
    active_tickers.append(ticker)
def choose_median(name, builder, grid, tune_data, min_trades: int = 0):
    scored = []
    scored_all = []
    for params in grid:
        strat = builder(**params)
        res = run_experiment(name=name, strategy=strat, data=tune_data)
        metric = res["metrics"].get("sharpe_ratio", 0.0)
        metric = np.nan_to_num(metric, nan=-1e9)
        trades = trade_count(res)
        scored_all.append((metric, params, res, trades))
        if trades >= min_trades:
            scored.append((metric, params, res, trades))
    if not scored:
        scored = scored_all
    scored.sort(key=lambda x: x[0])
    mid_idx = len(scored) // 2
    _, mid_params, mid_res, _ = scored[mid_idx]
    return mid_params, mid_res


def choose_median_rl(name, trainer, strat_builder, grid, tune_data, min_trades: int = 0):
    scored = []
    scored_all = []
    for params in grid:
        agent = trainer(**params)
        strat = strat_builder(agent)
        res = run_experiment(name=name, strategy=strat, data=tune_data)
        metric = res["metrics"].get("sharpe_ratio", 0.0)
        metric = np.nan_to_num(metric, nan=-1e9)
        trades = trade_count(res)
        scored_all.append((metric, params, res, trades, agent))
        if trades >= min_trades:
            scored.append((metric, params, res, trades, agent))
    if not scored:
        scored = scored_all
    scored.sort(key=lambda x: x[0])
    mid_idx = len(scored) // 2
    _, mid_params, _, _, mid_agent = scored[mid_idx]
    return mid_params, mid_agent



def run_for_ticker(ticker):
    train_df = train_histories[ticker]
    val_df = validation_histories[ticker]
    test_df = backtest_data[ticker]
    seed = ticker_seed(GLOBAL_SEED, ticker)
    set_global_seed(seed)
    lstm_model = train_lstm_model(
        train_df,
        lookback=LSTM_LOOKBACK,
        epochs=5 if FAST_MODE else 20,
        batch_size=128 if FAST_MODE else 64
    )
    dqn_grid = [
        {"episodes": 50, "batch_size": 64, "warmup": 150, "epsilon_decay": 0.995},
        {"episodes": 60, "batch_size": 64, "warmup": 200, "epsilon_decay": 0.995},
        {"episodes": 80, "batch_size": 64, "warmup": 200, "epsilon_decay": 0.997},
    ] if FAST_MODE else [
        {"episodes": 200, "batch_size": 128, "warmup": 500, "epsilon_decay": 0.998},
        {"episodes": 300, "batch_size": 128, "warmup": 800, "epsilon_decay": 0.999},
        {"episodes": 400, "batch_size": 128, "warmup": 1000, "epsilon_decay": 0.999},
    ]
    _, dqn_agent = choose_median_rl(
        f"DQN_{ticker}_VAL",
        lambda **p: train_dqn_model(
            train_df,
            lookback=DQN_LOOKBACK,
            allow_short=ALLOW_SHORT,
            seed=seed + 11,
            **p,
        ),
        lambda agent: DQNStrategy(agent=agent, data=val_df, lookback=DQN_LOOKBACK, allow_short=ALLOW_SHORT),
        dqn_grid,
        val_df,
        min_trades=1,
    )
    svm_model, svm_threshold = train_svm_trader(
        train_df,
        lookback=SVM_LOOKBACK,
        C=1.0,
        kernel="rbf",
        threshold=0.50
    )
    ppo_grid = [
        {"rollouts": 40, "steps_per_rollout": 192, "update_epochs": 3, "batch_size": 64},
        {"rollouts": 60, "steps_per_rollout": 256, "update_epochs": 3, "batch_size": 64},
        {"rollouts": 80, "steps_per_rollout": 256, "update_epochs": 4, "batch_size": 64},
    ] if FAST_MODE else [
        {"rollouts": 150, "steps_per_rollout": 256, "update_epochs": 6, "batch_size": 128},
        {"rollouts": 200, "steps_per_rollout": 512, "update_epochs": 8, "batch_size": 128},
        {"rollouts": 250, "steps_per_rollout": 512, "update_epochs": 8, "batch_size": 128},
    ]
    _, ppo_agent = choose_median_rl(
        f"PPO_{ticker}_VAL",
        lambda **p: train_ppo_trader(
            train_df,
            lookback=PPO_LOOKBACK,
            allow_short=ALLOW_SHORT,
            seed=seed + 23,
            **p,
        ),
        lambda agent: PPOStrategy(agent=agent, data=val_df, lookback=PPO_LOOKBACK, allow_short=ALLOW_SHORT),
        ppo_grid,
        val_df,
        min_trades=1,
    )
    a2c_grid = [
        {"rollouts": 80, "rollout_len": 96},
        {"rollouts": 120, "rollout_len": 128},
        {"rollouts": 150, "rollout_len": 128},
    ] if FAST_MODE else [
        {"rollouts": 200, "rollout_len": 128},
        {"rollouts": 300, "rollout_len": 256},
        {"rollouts": 400, "rollout_len": 256},
    ]
    _, a2c_agent = choose_median_rl(
        f"A2C_{ticker}_VAL",
        lambda **p: train_a2c_trader(
            train_df,
            lookback=A2C_LOOKBACK,
            allow_short=ALLOW_SHORT,
            seed=seed + 37,
            **p,
        ),
        lambda agent: A2CStrategy(agent=agent, data=val_df, lookback=A2C_LOOKBACK, allow_short=ALLOW_SHORT),
        a2c_grid,
        val_df,
        min_trades=1,
    )
    rsi_grid = [
        {"lower_threshold": 30, "upper_threshold": 70, "exit_long_threshold": 55, "exit_short_threshold": 45,
         "allow_short": ALLOW_SHORT},
        {"lower_threshold": 35, "upper_threshold": 65, "exit_long_threshold": 55, "exit_short_threshold": 45,
         "allow_short": ALLOW_SHORT},
        {"lower_threshold": 40, "upper_threshold": 60, "exit_long_threshold": 50, "exit_short_threshold": 50,
         "allow_short": ALLOW_SHORT},
    ] if FAST_MODE else [
        {"lower_threshold": 30, "upper_threshold": 70, "exit_long_threshold": 55, "exit_short_threshold": 45,
         "allow_short": ALLOW_SHORT},
        {"lower_threshold": 35, "upper_threshold": 65, "exit_long_threshold": 55, "exit_short_threshold": 45,
         "allow_short": ALLOW_SHORT},
        {"lower_threshold": 40, "upper_threshold": 60, "exit_long_threshold": 50, "exit_short_threshold": 50,
         "allow_short": ALLOW_SHORT},
    ]
    rsi_params, _ = choose_median(
        f"RSI_{ticker}",
        lambda **p: RSIStrategy(data=val_df, period=14, **p),
        rsi_grid,
        val_df
    )
    macd_grid = [
        {"allow_short": ALLOW_SHORT, "band": 0.0, "trend_filter": 0},
        {"allow_short": ALLOW_SHORT, "band": 0.5, "trend_filter": 0},
        {"allow_short": ALLOW_SHORT, "band": 0.0, "trend_filter": 50},
    ] if FAST_MODE else [
        {"allow_short": ALLOW_SHORT, "band": 0.0, "trend_filter": 0},
        {"allow_short": ALLOW_SHORT, "band": 0.5, "trend_filter": 0},
        {"allow_short": ALLOW_SHORT, "band": 0.0, "trend_filter": 50},
        {"allow_short": ALLOW_SHORT, "band": 0.5, "trend_filter": 50},
    ]
    macd_params, _ = choose_median(
        f"MACD_{ticker}",
        lambda **p: MACDStrategy(data=val_df, **p),
        macd_grid,
        val_df
    )
    svm_grid = [
        {
            "long_threshold": 0.47,
            "short_threshold": 0.47,
            "exit_long_threshold": 0.465,
            "exit_short_threshold": 0.485,
            "max_holding_bars": 4,
            "cooldown_bars": 0,
            "allow_short": ALLOW_SHORT,
        },
        {
            "long_threshold": 0.48,
            "short_threshold": 0.48,
            "exit_long_threshold": 0.47,
            "exit_short_threshold": 0.49,
            "max_holding_bars": 6,
            "cooldown_bars": 0,
            "allow_short": ALLOW_SHORT,
        },
        {
            "long_threshold": 0.49,
            "short_threshold": 0.49,
            "exit_long_threshold": 0.48,
            "exit_short_threshold": 0.50,
            "max_holding_bars": 8,
            "cooldown_bars": 1,
            "allow_short": ALLOW_SHORT,
        },
    ] if FAST_MODE else [
        {
            "long_threshold": 0.48,
            "short_threshold": 0.48,
            "exit_long_threshold": 0.47,
            "exit_short_threshold": 0.49,
            "max_holding_bars": 8,
            "cooldown_bars": 1,
            "allow_short": ALLOW_SHORT,
        },
        {
            "long_threshold": 0.49,
            "short_threshold": 0.49,
            "exit_long_threshold": 0.48,
            "exit_short_threshold": 0.50,
            "max_holding_bars": 12,
            "cooldown_bars": 1,
            "allow_short": ALLOW_SHORT,
        },
        {
            "long_threshold": 0.50,
            "short_threshold": 0.50,
            "exit_long_threshold": 0.49,
            "exit_short_threshold": 0.51,
            "max_holding_bars": 20,
            "cooldown_bars": 2,
            "allow_short": ALLOW_SHORT,
        },
    ]
    svm_min_trades = max(10, len(val_df) // 120)
    svm_params, _ = choose_median(
        f"SVM_{ticker}",
        lambda **p: SVMStrategy(model=svm_model, data=val_df, lookback=SVM_LOOKBACK, **p),
        svm_grid,
        val_df,
        min_trades=svm_min_trades
    )
    lstm_grid = [
        {"threshold": 0.0001, "exit_threshold": 0.0, "max_holding_bars": 10, "cooldown_bars": 1},
        {"threshold": 0.0002, "exit_threshold": 0.00005, "max_holding_bars": 12, "cooldown_bars": 2},
        {"threshold": 0.0004, "exit_threshold": 0.0001, "max_holding_bars": 14, "cooldown_bars": 2},
    ] if FAST_MODE else [
        {"threshold": 0.00005, "exit_threshold": 0.0, "max_holding_bars": 12, "cooldown_bars": 1},
        {"threshold": 0.0001, "exit_threshold": 0.00002, "max_holding_bars": 14, "cooldown_bars": 2},
        {"threshold": 0.0002, "exit_threshold": 0.00005, "max_holding_bars": 16, "cooldown_bars": 2},
        {"threshold": 0.0004, "exit_threshold": 0.0001, "max_holding_bars": 18, "cooldown_bars": 3},
        {"threshold": 0.0006, "exit_threshold": 0.0002, "max_holding_bars": 20, "cooldown_bars": 3},
    ]
    lstm_params, lstm_val_best = choose_median(
        f"LSTM_{ticker}",
        lambda **p: LSTMStrategy(model=lstm_model, data=val_df, lookback=LSTM_LOOKBACK, allow_short=ALLOW_SHORT, **p),
        lstm_grid,
        val_df
    )
    if not has_active_position(lstm_val_best):
        fallback_lstm_grid = [
            {"threshold": 0.00005, "exit_threshold": 0.0, "max_holding_bars": 8, "cooldown_bars": 1},
            {"threshold": 0.0, "exit_threshold": 0.0, "max_holding_bars": 6, "cooldown_bars": 0},
        ]
        fallback_params, fallback_best = choose_median(
            f"LSTM_FB_{ticker}",
            lambda **p: LSTMStrategy(model=lstm_model, data=val_df, lookback=LSTM_LOOKBACK, allow_short=ALLOW_SHORT, **p),
            fallback_lstm_grid,
            val_df
        )
        if has_active_position(fallback_best):
            lstm_params = fallback_params
    lstm_result = run_experiment(
        f"LSTM_{ticker}_TEST",
        LSTMStrategy(
            model=lstm_model,
            data=test_df,
            lookback=LSTM_LOOKBACK,
            allow_short=ALLOW_SHORT,
            **lstm_params
        ),
        test_df
    )
    if trade_count(lstm_result) == 0:
        print(f"LSTM fallback for {ticker}: no trades on test, using quantile threshold (long-only).")
        q_thr = lstm_quantile_threshold(lstm_model, val_df, LSTM_LOOKBACK, q=0.6)
        lstm_result = run_experiment(
            f"LSTM_{ticker}_TEST_Q",
            LSTMStrategy(
                model=lstm_model,
                data=test_df,
                lookback=LSTM_LOOKBACK,
                allow_short=False,
                threshold=q_thr,
                exit_threshold=q_thr,
                max_holding_bars=8,
                cooldown_bars=0,
            ),
            test_df
        )
    svm_result = run_experiment(
        f"SVM_{ticker}_TEST",
        SVMStrategy(model=svm_model, data=test_df, lookback=SVM_LOOKBACK, **svm_params),
        test_df
    )
    if trade_count(svm_result) == 0:
        print(f"SVM fallback for {ticker}: no trades on test, using quantile thresholds.")
        svm_params_q = svm_quantile_params(
            svm_model,
            val_df,
            lookback=SVM_LOOKBACK,
            long_q=0.6,
            short_q=0.4,
            allow_short=ALLOW_SHORT
        )
        svm_result = run_experiment(
            f"SVM_{ticker}_TEST_Q",
            SVMStrategy(model=svm_model, data=test_df, lookback=SVM_LOOKBACK, **svm_params_q),
            test_df
        )

    results = {
        "B&H": run_experiment(f"B&H_{ticker}_TEST", BuyAndHoldStrategy(), test_df),
        "RSI": run_experiment(
            f"RSI_{ticker}_TEST",
            RSIStrategy(data=test_df, period=14, **rsi_params),
            test_df
        ),
        "MACD": run_experiment(
            f"MACD_{ticker}_TEST",
            MACDStrategy(data=test_df, **macd_params),
            test_df
        ),
        "LSTM": lstm_result,
        "DQN": run_experiment("DQN",
                              DQNStrategy(agent=dqn_agent, data=test_df, lookback=DQN_LOOKBACK, allow_short=ALLOW_SHORT),
                              test_df),
        "SVM": svm_result,
        "PPO": run_experiment("PPO",
                              PPOStrategy(agent=ppo_agent, data=test_df, lookback=PPO_LOOKBACK, allow_short=ALLOW_SHORT),
                              test_df),
        "A2C": run_experiment("A2C",
                              A2CStrategy(agent=a2c_agent, data=test_df, lookback=A2C_LOOKBACK, allow_short=ALLOW_SHORT),
                              test_df),
    }
    return results


all_metrics = []
per_ticker_equity = []  # (ticker, dates, results)
if not active_tickers:
    print("No tickers with sufficient data after alignment.")
    exit()

for ticker in active_tickers:
    print(f"=== Running for {ticker} ===")
    results = run_for_ticker(ticker)

    metrics_df = pd.DataFrame.from_dict(
        {name: res["metrics"] for name, res in results.items()},
        orient="index"
    )
    metrics_df["ticker"] = ticker
    all_metrics.append(metrics_df)

    print(metrics_df)

    dates = backtest_data[ticker]["date"] if "date" in backtest_data[ticker].columns else None
    per_ticker_equity.append((ticker, dates, results))
combined = pd.concat(all_metrics)
avg_metrics = combined.groupby(combined.index).mean(numeric_only=True)
print("=== Average metrics across tickers ===")
print(avg_metrics)
with pd.ExcelWriter("outputs/metrics_summary.xlsx") as writer:
    combined.to_excel(writer, sheet_name="per_ticker")
    avg_metrics.to_excel(writer, sheet_name="average")
if per_ticker_equity:
    if SAVE_PLOTS:
        PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ticker, dates, results in per_ticker_equity:
        per_ticker_path = (PLOT_OUTPUT_DIR / f"equity_{ticker}.png") if SAVE_PLOTS else None
        plot_equity_curves(
            results,
            title=f"Equity Curve ({ticker})",
            dates=dates,
            normalize_index=True,
            index_base=10_000.0,
            show_signal_changes=SHOW_SIGNAL_LABELS,
            signal_label_strategies=SIGNAL_LABEL_STRATEGIES,
            signal_label_offset_bars=SIGNAL_LABEL_OFFSET_BARS,
            interactive_legend=INTERACTIVE_STRATEGY_TOGGLE,
            interactive_labels_only=INTERACTIVE_LABELS_ONLY,
            signal_labels_visible_default=SIGNAL_LABELS_VISIBLE_DEFAULT,
            save_path=str(per_ticker_path) if per_ticker_path else None,
            show_plot=SHOW_PLOTS,
        )
        if per_ticker_path:
            print(f"Saved plot: {per_ticker_path}")
    back_start_ts = pd.to_datetime(BACKTEST_START)
    back_end_ts = pd.to_datetime(BACKTEST_END)
    all_dates = pd.Index(sorted(set(pd.concat([pd.Series(d) for _, d, _ in per_ticker_equity]))))
    all_dates = all_dates[(all_dates >= back_start_ts) & (all_dates <= back_end_ts)]

    avg_equity = {}
    for name in per_ticker_equity[0][2].keys():
        series_list = []
        for _, dts, res in per_ticker_equity:
            eq = np.asarray(res[name]["equity_curve"])
            s = pd.Series(eq, index=pd.to_datetime(dts))
            series_list.append(s.reindex(all_dates))
        df_eq = pd.concat(series_list, axis=1)
        mean_curve = df_eq.mean(axis=1, skipna=True)
        avg_equity[name] = mean_curve.values

    dates = all_dates
    avg_results = {
        name: {
            "equity_curve": curve,
            "returns": np.concatenate([[0.0], np.diff(curve) / curve[:-1]])
        }
        for name, curve in avg_equity.items()
    }

    avg_path = (PLOT_OUTPUT_DIR / "equity_average.png") if SAVE_PLOTS else None
    plot_equity_curves(
        avg_results,
        title="Average Equity Curve Across Tickers",
        dates=dates,
        normalize_index=True,
        index_base=10_000.0,
        show_signal_changes=False,
        interactive_legend=INTERACTIVE_STRATEGY_TOGGLE,
        interactive_labels_only=INTERACTIVE_LABELS_ONLY,
        signal_labels_visible_default=SIGNAL_LABELS_VISIBLE_DEFAULT,
        save_path=str(avg_path) if avg_path else None,
        show_plot=SHOW_PLOTS,
    )
    if avg_path:
        print(f"Saved plot: {avg_path}")
