"""Tests for the verdict recommender."""

import numpy as np
import pandas as pd
import pytest

from src.context.recommender import (
    VERDICT_EXTREME_CAUTION,
    VERDICT_FAVORABLE,
    VERDICT_NEUTRAL,
    VERDICT_UNFAVORABLE,
    make_recommendation,
)


def _make_analogs(outcomes: list[float], horizon: int = 14) -> pd.DataFrame:
    from datetime import date, timedelta

    start = date(2021, 1, 1)
    return pd.DataFrame(
        {
            "analog_date": [start + timedelta(days=i) for i in range(len(outcomes))],
            "similarity": [0.9 - i * 0.01 for i in range(len(outcomes))],
            f"outcome_{horizon}d": outcomes,
        }
    )


def _sig(signal="BUY", regime="choppy", strength=2, rsi_rank=0.5, rvol=0.3):
    return {
        "signal": signal,
        "signal_strength": strength,
        "regime": regime,
        "rsi_pct_rank": rsi_rank,
        "realized_vol_7d": rvol,
    }


def test_favorable_verdict():
    outcomes = [0.05] * 14 + [-0.02] * 6  # 70% win rate
    analogs = _make_analogs(outcomes)
    rec = make_recommendation(_sig(signal="BUY", regime="trend_up"), analogs)
    assert rec["verdict"] == VERDICT_FAVORABLE


def test_unfavorable_verdict():
    outcomes = [-0.05] * 14 + [0.02] * 6  # 30% win rate
    analogs = _make_analogs(outcomes)
    rec = make_recommendation(_sig(signal="SELL", regime="trend_down"), analogs)
    assert rec["verdict"] == VERDICT_UNFAVORABLE


def test_extreme_caution_overrides_all():
    outcomes = [0.05] * 20  # 100% win rate, but high_vol
    analogs = _make_analogs(outcomes)
    rec = make_recommendation(_sig(signal="BUY", regime="high_vol"), analogs)
    assert rec["verdict"] == VERDICT_EXTREME_CAUTION


def test_neutral_when_borderline():
    outcomes = [0.03] * 11 + [-0.03] * 9  # 55% win rate — below FAVORABLE threshold
    analogs = _make_analogs(outcomes)
    rec = make_recommendation(_sig(signal="BUY", regime="choppy"), analogs)
    assert rec["verdict"] == VERDICT_NEUTRAL


def test_keys_present():
    analogs = _make_analogs([0.01] * 20)
    rec = make_recommendation(_sig(), analogs)
    for key in ["verdict", "confidence", "rationale", "analog_summary", "caveats"]:
        assert key in rec


def test_disclaimer_always_in_caveats():
    analogs = _make_analogs([0.01] * 20)
    rec = make_recommendation(_sig(), analogs)
    assert any("not predictions" in c for c in rec["caveats"])


def test_empty_analogs():
    rec = make_recommendation(_sig(), pd.DataFrame())
    assert rec["verdict"] in (VERDICT_NEUTRAL, VERDICT_EXTREME_CAUTION)
    assert "caveats" in rec


def test_confidence_range():
    analogs = _make_analogs([0.05] * 14 + [-0.02] * 6)
    rec = make_recommendation(_sig(signal="BUY"), analogs)
    assert 0.0 <= rec["confidence"] <= 1.0
