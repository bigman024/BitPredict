import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="BTC buy/sell signal CLI", no_args_is_help=True)
console = Console()


@app.command()
def stats(
    ticker: str = typer.Option("BTC-USD", help="Asset ticker"),
    interval: str = typer.Option("1d", help="Interval: 1h | 4h | 1d"),
    period: str = typer.Option("2y", help="History period (yfinance format: 1y, 2y, max)"),
    refresh: bool = typer.Option(False, "--refresh", help="Force re-fetch, skip cache"),
) -> None:
    """Print descriptive statistics and moving averages for BTC price data."""
    from src.ingestion.fetcher import fetch_ohlcv
    from src.stats.descriptive import compute_stats, format_summary

    console.print(f"Fetching {period} of {interval} data for [bold cyan]{ticker}[/bold cyan]...")
    df = fetch_ohlcv(ticker, interval=interval, period=period, force_refresh=refresh)
    console.print(f"[dim]{len(df)} periods  ({df.index[0].date()} → {df.index[-1].date()})[/dim]\n")

    s = compute_stats(df)
    console.print(format_summary(s))


@app.command()
def signals(
    ticker: str = typer.Option("BTC-USD", help="Asset ticker"),
    interval: str = typer.Option("1d", help="Interval: 1h | 4h | 1d"),
    period: str = typer.Option("2y", help="History period"),
    n: int = typer.Option(10, help="Show last N non-HOLD signals"),
    refresh: bool = typer.Option(False, "--refresh", help="Force re-fetch, skip cache"),
) -> None:
    """Show current BUY/SELL signal and recent signal history."""
    from src.ingestion.fetcher import fetch_ohlcv
    from src.signals.generator import generate_signals

    console.print(f"Fetching {period} of {interval} data for [bold cyan]{ticker}[/bold cyan]...")
    df = fetch_ohlcv(ticker, interval=interval, period=period, force_refresh=refresh)
    df = generate_signals(df)

    last = df.iloc[-1]
    sig = last["signal"]
    color = {"BUY": "bold green", "SELL": "bold red", "HOLD": "yellow"}.get(sig, "white")
    console.print(
        f"\nCurrent signal ({df.index[-1].date()}  close=${last['close']:,.0f}):  "
        f"[{color}]{sig}[/{color}]  "
        f"strength={last['signal_strength']}/3  "
        f"| RSI={last['rsi']:.0f}  MACD_hist={last['macd_hist']:+.0f}  BB%={last['bb_pct']:.2f}\n"
    )

    history = df[df["signal"] != "HOLD"].tail(n)
    if history.empty:
        console.print("[dim]No non-HOLD signals in this period.[/dim]")
        return

    table = Table(title=f"Last {len(history)} signals (non-HOLD)", show_lines=False)
    table.add_column("Date", style="dim")
    table.add_column("Close", justify="right")
    table.add_column("Signal", justify="center")
    table.add_column("Str", justify="center")
    table.add_column("Rationale")

    for date, row in history.iterrows():
        sig_color = "green" if row["signal"] == "BUY" else "red"
        table.add_row(
            str(date.date()),
            f"${row['close']:,.0f}",
            f"[{sig_color}]{row['signal']}[/{sig_color}]",
            str(row["signal_strength"]),
            row["rationale"],
        )

    console.print(table)


@app.command()
def backtest(
    ticker: str = typer.Option("BTC-USD", help="Asset ticker"),
    interval: str = typer.Option("1d", help="Interval: 1h | 4h | 1d"),
    period: str = typer.Option("2y", help="History period"),
    capital: float = typer.Option(10_000.0, help="Starting capital in USD"),
    fee: float = typer.Option(0.001, help="Fee per trade leg as a fraction (0.001 = 0.1%)"),
    refresh: bool = typer.Option(False, "--refresh", help="Force re-fetch, skip cache"),
) -> None:
    """Backtest the confluence signal strategy over historical data."""
    from src.backtest.engine import run_backtest
    from src.ingestion.fetcher import fetch_ohlcv
    from src.signals.generator import generate_signals

    console.print(f"Fetching {period} of {interval} data for [bold cyan]{ticker}[/bold cyan]...")
    df = fetch_ohlcv(ticker, interval=interval, period=period, force_refresh=refresh)
    df = generate_signals(df)
    result = run_backtest(df, initial_capital=capital, fee_pct=fee)

    m = result["metrics"]
    alpha_color = "green" if m["alpha"] >= 0 else "red"
    ret_color = "green" if m["total_return_pct"] >= 0 else "red"

    console.print("\n[bold]Performance Metrics[/bold]")
    metrics_table = Table(show_header=False, box=None, padding=(0, 2))
    metrics_table.add_column("Metric", style="dim")
    metrics_table.add_column("Value", justify="right")

    metrics_table.add_row("Period", f"{df.index[0].date()} → {df.index[-1].date()}")
    metrics_table.add_row("Starting capital", f"${m['initial_capital']:,.0f}")
    metrics_table.add_row("Final capital", f"${m['final_capital']:,.0f}")
    metrics_table.add_row(
        "Strategy return",
        f"[{ret_color}]{m['total_return_pct']:+.1f}%[/{ret_color}]",
    )
    metrics_table.add_row("Buy & hold return", f"{m['buy_hold_return_pct']:+.1f}%")
    metrics_table.add_row(
        "Alpha vs buy & hold",
        f"[{alpha_color}]{m['alpha']:+.1f}%[/{alpha_color}]",
    )
    metrics_table.add_row("Trades", str(m["n_trades"]))
    metrics_table.add_row("Win rate", f"{m['win_rate']:.1f}%")
    metrics_table.add_row("Avg trade", f"{m['avg_trade_pct']:+.2f}%")
    metrics_table.add_row("Best trade", f"{m['best_trade_pct']:+.2f}%")
    metrics_table.add_row("Worst trade", f"{m['worst_trade_pct']:+.2f}%")
    metrics_table.add_row("Max drawdown", f"{m['max_drawdown_pct']:.1f}%")
    metrics_table.add_row("Sharpe ratio", f"{m['sharpe_ratio']:.3f}")
    console.print(metrics_table)

    trades = result["trades"]
    if trades:
        console.print(f"\n[bold]Trade Log[/bold] (last {min(20, len(trades))} of {len(trades)})")
        trade_table = Table(show_lines=False)
        trade_table.add_column("Entry", style="dim")
        trade_table.add_column("Exit", style="dim")
        trade_table.add_column("Entry $", justify="right")
        trade_table.add_column("Exit $", justify="right")
        trade_table.add_column("P&L %", justify="right")
        trade_table.add_column("P&L $", justify="right")

        for t in trades[-20:]:
            pnl_color = "green" if t["pnl_usd"] > 0 else "red"
            trade_table.add_row(
                str(t["entry_date"].date()) if hasattr(t["entry_date"], "date") else str(t["entry_date"]),
                str(t["exit_date"].date()) if hasattr(t["exit_date"], "date") else str(t["exit_date"]),
                f"${t['entry_price']:,.0f}",
                f"${t['exit_price']:,.0f}",
                f"[{pnl_color}]{t['pnl_pct']:+.2f}%[/{pnl_color}]",
                f"[{pnl_color}]{t['pnl_usd']:+,.0f}[/{pnl_color}]",
            )
        console.print(trade_table)
    else:
        console.print("[dim]No completed trades in this period.[/dim]")


@app.command()
def tune(
    period: str = typer.Option("5y", help="History period for tuning data"),
    fee: float = typer.Option(0.001, help="Fee per trade leg as a fraction"),
    top_n: int = typer.Option(10, help="Top N candidates to re-evaluate on validation set"),
) -> None:
    """Run threshold grid search and print train/val/test results."""
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, "scripts/tune.py"],
        capture_output=False,
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    app()
