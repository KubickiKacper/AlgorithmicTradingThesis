import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from strategies.utils import compute_rsi


def plot_equity_curves(
    results: dict,
    title: str = "Equity Curve Comparison",
    dates=None,
    normalize_index: bool = False,
    index_base: float = 10_000.0,
    show_signal_changes: bool = False,
    signal_label_strategies=None,
    signal_label_offset_bars: int = 0,
    interactive_legend: bool = False,
    interactive_labels_only: bool = True,
    signal_labels_visible_default: bool = True,
    save_path: str | None = None,
    show_plot: bool = True,
):

    fig, ax = plt.subplots(figsize=(12, 6))
    label_filter = set(signal_label_strategies) if signal_label_strategies else None
    strategy_line_artists = {}
    strategy_signal_artists = {}

    for name, res in results.items():
        equity = np.asarray(res["equity_curve"], dtype=float)
        if normalize_index and len(equity) > 0 and equity[0] != 0:
            equity_to_plot = (equity / equity[0]) * index_base
        else:
            equity_to_plot = equity

        if dates is not None:
            x_values = np.asarray(dates)
            line, = ax.plot(x_values, equity_to_plot, label=name)
        else:
            x_values = np.arange(len(equity_to_plot))
            line, = ax.plot(x_values, equity_to_plot, label=name)
        strategy_line_artists[name] = line
        strategy_signal_artists[name] = []

        positions = res.get("positions")
        should_label_this_strategy = label_filter is None or name in label_filter
        if show_signal_changes and should_label_this_strategy and positions is not None:
            positions = np.asarray(positions)
            if len(positions) == len(equity_to_plot):
                change_idx = np.where(positions[1:] != positions[:-1])[0] + 1
                for idx in change_idx:
                    pos = int(positions[idx])
                    marker = "^" if pos == 1 else ("v" if pos == -1 else "o")
                    color = "green" if pos == 1 else ("red" if pos == -1 else "gray")
                    text = "L" if pos == 1 else ("S" if pos == -1 else "H")
                    plot_idx = min(max(idx + signal_label_offset_bars, 0), len(equity_to_plot) - 1)
                    marker_artist = ax.scatter(
                        x_values[plot_idx],
                        equity_to_plot[plot_idx],
                        marker=marker,
                        color=color,
                        s=20,
                        zorder=5,
                    )
                    marker_artist.set_visible(signal_labels_visible_default)
                    label_artist = ax.annotate(
                        text,
                        (x_values[plot_idx], equity_to_plot[plot_idx]),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=6,
                        color=color,
                    )
                    label_artist.set_visible(signal_labels_visible_default)
                    strategy_signal_artists[name].extend([marker_artist, label_artist])

    ax.set_title(title)
    ax.set_xlabel("Date" if dates is not None else "Time")
    ax.set_ylabel(f"Portfolio Value (Indexed to {index_base:.0f})" if normalize_index else "Portfolio Value")
    legend = ax.legend()
    if interactive_legend and legend is not None:
        legend_to_strategy = {}
        strategy_to_legend = {}
        for leg_line, leg_text in zip(legend.get_lines(), legend.get_texts()):
            strategy_name = leg_text.get_text()
            leg_line.set_picker(True)
            leg_line.set_pickradius(8)
            leg_text.set_picker(True)
            legend_to_strategy[leg_line] = strategy_name
            legend_to_strategy[leg_text] = strategy_name
            strategy_to_legend[strategy_name] = (leg_line, leg_text)
            if interactive_labels_only and not signal_labels_visible_default:
                if strategy_signal_artists.get(strategy_name):
                    leg_text.set_alpha(0.35)

        def _on_pick(event):
            artist = event.artist
            if artist not in legend_to_strategy:
                return

            strategy_name = legend_to_strategy[artist]
            leg_line, leg_text = strategy_to_legend[strategy_name]
            if interactive_labels_only:
                label_artists = strategy_signal_artists.get(strategy_name, [])
                if not label_artists:
                    return
                new_visible = not label_artists[0].get_visible()
                for a in label_artists:
                    a.set_visible(new_visible)
                leg_line.set_alpha(1.0)
                leg_text.set_alpha(1.0 if new_visible else 0.35)
                fig.canvas.draw_idle()
            else:
                line_artist = strategy_line_artists.get(strategy_name)
                label_artists = strategy_signal_artists.get(strategy_name, [])
                if line_artist is None:
                    return
                new_visible = not line_artist.get_visible()
                line_artist.set_visible(new_visible)
                for a in label_artists:
                    a.set_visible(new_visible)

                alpha = 1.0 if new_visible else 0.25
                leg_line.set_alpha(alpha)
                leg_text.set_alpha(alpha)
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("pick_event", _on_pick)

    ax.grid(True)
    if dates is not None:
        plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_rsi(
    close_prices,
    period: int = 14,
    lower: float = 30,
    upper: float = 70,
    title: str = "RSI"
):
    rsi = compute_rsi(close_prices, period=period)

    fig, (ax_price, ax_rsi) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax_price.plot(close_prices.values, label="Close", color="black")
    ax_price.set_ylabel("Price")
    ax_price.legend()
    ax_price.grid(True, alpha=0.3)

    ax_rsi.plot(rsi.values, label=f"RSI {period}", color="orange")
    ax_rsi.axhline(lower, color="red", linestyle="--", alpha=0.7, label="Lower")
    ax_rsi.axhline(upper, color="green", linestyle="--", alpha=0.7, label="Upper")
    ax_rsi.set_ylabel("RSI")
    ax_rsi.set_xlabel("Time")
    ax_rsi.legend()
    ax_rsi.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
