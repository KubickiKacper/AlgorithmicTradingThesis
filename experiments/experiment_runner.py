from backtesting.backtester import Backtester
from backtesting.metrics import evaluate_strategy

def run_experiment(
    name,
    strategy,
    data,
    initial_capital=10_000,
    transaction_cost=0.0
):
    bt = Backtester(
        data=data,
        strategy=strategy,
        initial_capital=initial_capital,
        transaction_cost=transaction_cost
    )

    result = bt.run()

    metrics = evaluate_strategy(
        returns=result["returns"],
        equity_curve=result["equity_curve"]
    )

    return {
        "name": name,
        "metrics": metrics,
        "equity_curve": result["equity_curve"],
        "returns": result["returns"],
        "positions": result["positions"],
    }
