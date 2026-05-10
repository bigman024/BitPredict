from __future__ import annotations

import numpy as np
import pandas as pd


SWING_MIN_DAYS = 3
SWING_MAX_DAYS = 21


def swing_metrics(result: dict, split_name: str = "", fee_pct: float = 0.001) -> dict:
    """Compute swing-trading-specific metrics from a run_backtest() result dict."""
    m = result["metrics"]
    trades = result["trades"]
    equity = result["equity_curve"]

    hold_days = [t["hold_days"] for t in trades] if trades else []
    avg_hold = float(np.mean(hold_days)) if hold_days else 0.0
    in_window = [h for h in hold_days if SWING_MIN_DAYS <= h <= SWING_MAX_DAYS]
    in_window_count = len(in_window)

    # Hit rate only on in-window trades
    in_window_trades = [t for t in trades if SWING_MIN_DAYS <= t["hold_days"] <= SWING_MAX_DAYS]
    in_window_winners = [t for t in in_window_trades if t["pnl_usd"] > 0]
    in_window_hit_rate = (
        len(in_window_winners) / len(in_window_trades) * 100 if in_window_trades else 0.0
    )

    # Statistical significance vs buy-and-hold via bootstrap
    btc_daily_ret = equity.pct_change().dropna()
    # BTC daily return proxy: equity when holding BTC continuously
    # We compare strategy's compounded daily return mean vs BTC's
    n_boot = 5_000
    rng = np.random.default_rng(42)
    strategy_mean = float(btc_daily_ret.mean())

    # Bootstrap the strategy's daily return distribution
    boot_means = np.array([
        rng.choice(btc_daily_ret.values, size=len(btc_daily_ret), replace=True).mean()
        for _ in range(n_boot)
    ])
    # p-value: fraction of bootstrap samples below 0 (two-sided: beating zero mean)
    # More useful: compare mean to BTC buy-hold daily return
    bh_daily = (1 + m["buy_hold_return_pct"] / 100) ** (1 / max(len(btc_daily_ret), 1)) - 1
    p_value = float(np.mean(boot_means <= bh_daily))
    significant = p_value < 0.05

    qualifies_as_swing = SWING_MIN_DAYS <= avg_hold <= SWING_MAX_DAYS

    return {
        "split": split_name,
        "total_return_pct": m["total_return_pct"],
        "buy_hold_return_pct": m["buy_hold_return_pct"],
        "alpha": m["alpha"],
        "sharpe_ratio": m["sharpe_ratio"],
        "max_drawdown_pct": m["max_drawdown_pct"],
        "n_trades": m["n_trades"],
        "win_rate": m["win_rate"],
        "avg_hold_days": round(avg_hold, 1),
        "trades_per_month": m["trades_per_month"],
        "fee_drag_pct": m["fee_drag_pct"],
        "in_window_trades": in_window_count,
        "in_window_hit_rate": round(in_window_hit_rate, 1),
        "qualifies_as_swing": qualifies_as_swing,
        "vs_bh_pvalue": round(p_value, 3),
        "vs_bh_significant": significant,
    }
