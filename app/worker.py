"""Background QThread for data fetching — keeps UI responsive during load."""

from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal


def _build_context_snapshot(df_onchain, df_macro, df_price) -> dict:
    """Extract the latest on-chain and macro readings as plain scalars."""
    ctx: dict = {}
    if not df_onchain.empty:
        for col in ["active_addresses", "tx_count", "hash_rate", "mempool_bytes"]:
            if col in df_onchain.columns:
                s = df_onchain[col].dropna()
                ctx[col] = float(s.iloc[-1]) if not s.empty else float("nan")

    if not df_macro.empty:
        for col in ["dxy", "spy", "gld", "tlt", "vix", "eth_usd"]:
            if col in df_macro.columns:
                s = df_macro[col].dropna()
                ctx[col] = float(s.iloc[-1]) if not s.empty else float("nan")

    # 30d % change for cross-asset prices
    if not df_macro.empty and len(df_macro) > 30:
        for col in ["dxy", "spy", "gld", "tlt", "vix"]:
            if col in df_macro.columns:
                s = df_macro[col].dropna()
                if len(s) > 30:
                    ctx[f"{col}_30d_chg"] = float(s.iloc[-1] / s.iloc[-31] - 1)

    # BTC 30d change
    if len(df_price) > 30:
        ctx["btc_30d_chg"] = float(
            df_price["close"].iloc[-1] / df_price["close"].iloc[-31] - 1
        )

    return ctx


class DataWorker(QThread):
    """Fetches signal + analogs + recommendation off the main thread."""

    ready = pyqtSignal(dict, object, dict)   # signal_dict, analogs_df, rec_dict
    error = pyqtSignal(str)

    def __init__(self, interval: str = "1d", n_analogs: int = 20,
                 horizon: int = 14, force_refresh: bool = False):
        super().__init__()
        self.interval = interval
        self.n_analogs = n_analogs
        self.horizon = horizon
        self.force_refresh = force_refresh

    def run(self):
        try:
            from src.analogs.matcher import find_analogs
            from src.context.recommender import make_recommendation
            from src.data.macro import fetch_macro
            from src.data.onchain import fetch_onchain
            from src.features.engineering import FEATURE_COLS, build_features
            from src.features.regime import add_regime
            from src.ingestion.fetcher import fetch_ohlcv
            from src.strategy import get_current_signal

            sig = get_current_signal(
                interval=self.interval, force_refresh=self.force_refresh
            )
            raw = fetch_ohlcv(interval=self.interval, force_refresh=False)
            df = add_regime(build_features(raw))
            cols = [c for c in FEATURE_COLS if c in df.columns]
            analogs = find_analogs(df, cols, n_analogs=self.n_analogs,
                                   outcome_horizons=[7, 14, 21])
            rec = make_recommendation(sig, analogs, horizon=self.horizon)

            df_onchain = fetch_onchain()
            df_macro = fetch_macro()
            ctx = _build_context_snapshot(df_onchain, df_macro, raw)
            sig["extended_context"] = ctx

            # CVD / order flow — fetch separately, fail gracefully
            try:
                from src.data.orderflow import fetch_cvd_daily
                df_cvd = fetch_cvd_daily(force_refresh=self.force_refresh)
                # Merge close price into CVD df so the panel can render the price subplot
                price_close = raw["close"].copy()
                if price_close.index.tz is not None:
                    price_close.index = price_close.index.tz_localize(None)
                df_cvd = df_cvd.join(price_close.rename("close"), how="left")
                sig["cvd_data"] = df_cvd if not df_cvd.empty else None
            except Exception:
                sig["cvd_data"] = None

            self.ready.emit(sig, analogs, rec)
        except Exception as exc:
            self.error.emit(str(exc))
