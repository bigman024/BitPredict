from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10_000.0,
    fee_pct: float = 0.001,
    stop_loss_pct: float | None = None,
    profit_target_pct: float | None = None,
    max_hold_days: int | None = None,
) -> dict:
    """Walk-forward backtest on a signals DataFrame.

    Rules:
      - Enter long at next bar's open on a BUY signal (avoids look-ahead).
      - Exit at next bar's open on a SELL signal.
      - One position at a time. No shorting.
      - Fee applied on both entry and exit legs.
      - Optional stop_loss_pct / profit_target_pct: checked against intrabar
        high/low on each bar while in position. Stop takes priority if both hit.
      - Optional max_hold_days: forced exit at next open if hold exceeds limit.

    Returns dict with keys: trades, equity_curve, metrics
    """
    if "signal" not in df.columns:
        raise ValueError("df must have a 'signal' column — run generate_signals() first")

    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    entry_date = None
    entry_bar = -1

    trades: list[dict] = []
    equity: list[float] = []

    opens = df["open"].values
    closes = df["close"].values
    highs = df["high"].values if "high" in df.columns else closes
    lows = df["low"].values if "low" in df.columns else closes
    signals = df["signal"].values
    dates = df.index

    def _close_position(exec_price: float, bar_i: int, note: str = "") -> None:
        nonlocal capital, position, entry_price, entry_date, entry_bar
        gross = position * exec_price
        net = gross * (1 - fee_pct)
        pnl = net - (position * entry_price * (1 + fee_pct))
        pnl_pct = (exec_price / entry_price - 1) * 100 - fee_pct * 200
        hold_days = (dates[bar_i] - entry_date).days
        record = {
            "entry_date": entry_date,
            "exit_date": dates[bar_i],
            "entry_price": entry_price,
            "exit_price": exec_price,
            "pnl_usd": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "hold_days": hold_days,
        }
        if note:
            record["note"] = note
        trades.append(record)
        capital = net
        position = 0.0
        entry_price = 0.0
        entry_date = None
        entry_bar = -1

    for i in range(len(df)):
        current_value = capital + position * closes[i]
        equity.append(current_value)

        if i == 0:
            continue

        # While in a position: check intrabar stops / targets / time stop first
        if position > 0.0:
            stop_triggered = (
                stop_loss_pct is not None
                and lows[i] <= entry_price * (1 - stop_loss_pct)
            )
            target_triggered = (
                profit_target_pct is not None
                and highs[i] >= entry_price * (1 + profit_target_pct)
            )
            time_triggered = (
                max_hold_days is not None
                and (dates[i] - entry_date).days >= max_hold_days
            )

            if stop_triggered:
                stop_price = entry_price * (1 - stop_loss_pct)
                _close_position(stop_price, i, note="stop-loss")
                continue
            if target_triggered:
                target_price = entry_price * (1 + profit_target_pct)
                _close_position(target_price, i, note="profit-target")
                continue
            if time_triggered:
                _close_position(opens[i], i, note="time-stop")
                continue

        prev_signal = signals[i - 1]
        exec_price = opens[i]

        if prev_signal == "BUY" and position == 0.0:
            cost = capital * (1 - fee_pct)
            position = cost / exec_price
            capital = 0.0
            entry_price = exec_price
            entry_date = dates[i]
            entry_bar = i

        elif prev_signal == "SELL" and position > 0.0:
            _close_position(exec_price, i)

    if position > 0.0:
        _close_position(closes[-1], len(df) - 1, note="open position — marked at last close")

    equity_series = pd.Series(equity, index=dates)
    final_capital = equity[-1] if equity else initial_capital
    period_days = (dates[-1] - dates[0]).days or 1

    total_return_pct = (final_capital / initial_capital - 1) * 100
    n_trades = len(trades)
    winners = [t for t in trades if t["pnl_usd"] > 0]
    win_rate = len(winners) / n_trades * 100 if n_trades else 0.0
    pnl_pcts = [t["pnl_pct"] for t in trades]
    avg_trade_pct = float(np.mean(pnl_pcts)) if pnl_pcts else 0.0
    best_trade_pct = float(max(pnl_pcts)) if pnl_pcts else 0.0
    worst_trade_pct = float(min(pnl_pcts)) if pnl_pcts else 0.0

    hold_days_list = [t["hold_days"] for t in trades]
    avg_hold_days = float(np.mean(hold_days_list)) if hold_days_list else 0.0

    trades_per_month = n_trades / (period_days / 30.44) if period_days > 0 else 0.0
    fee_drag_pct = n_trades * 2 * fee_pct * 100

    roll_max = equity_series.cummax()
    drawdown = (equity_series - roll_max) / roll_max * 100
    max_drawdown_pct = float(drawdown.min())

    daily_returns = equity_series.pct_change().dropna()
    sharpe = (
        float(daily_returns.mean() / daily_returns.std() * np.sqrt(365))
        if daily_returns.std() > 0
        else 0.0
    )

    buy_hold_return_pct = (closes[-1] / closes[0] - 1) * 100
    alpha = total_return_pct - buy_hold_return_pct

    metrics = {
        "total_return_pct": round(total_return_pct, 2),
        "buy_hold_return_pct": round(buy_hold_return_pct, 2),
        "alpha": round(alpha, 2),
        "n_trades": n_trades,
        "win_rate": round(win_rate, 1),
        "avg_trade_pct": round(avg_trade_pct, 2),
        "best_trade_pct": round(best_trade_pct, 2),
        "worst_trade_pct": round(worst_trade_pct, 2),
        "avg_hold_days": round(avg_hold_days, 1),
        "trades_per_month": round(trades_per_month, 2),
        "fee_drag_pct": round(fee_drag_pct, 3),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "initial_capital": initial_capital,
        "final_capital": round(final_capital, 2),
    }

    return {"trades": trades, "equity_curve": equity_series, "metrics": metrics}
