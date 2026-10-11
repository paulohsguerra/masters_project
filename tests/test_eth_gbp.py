"""Unit tests for src/data/eth_gbp on hand-built prices (no network)."""
import pandas as pd
import pytest

from src.data.eth_gbp import add_gbp, daily_rates


def hourly(rows):
    """rows: ('YYYY-MM-DD HH:MM', close)."""
    df = pd.DataFrame(rows, columns=["time", "close"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def test_daily_rates_mean_and_fx_carry():
    h = hourly(
        [
            ("2019-01-04 00:00", 100.0),  # Friday
            ("2019-01-04 23:00", 140.0),
            ("2019-01-05 12:00", 130.0),  # Saturday: no BoE fixing
        ]
    )
    fx = pd.Series([1.25, 1.30], index=pd.to_datetime(["2019-01-03", "2019-01-04"]))
    r = daily_rates(h, fx, "2019-01-04", "2019-01-07").set_index("date")

    assert r.loc["2019-01-04", "eth_usd"] == pytest.approx(120.0)
    assert r.loc["2019-01-04", "n_hours"] == 2
    assert r.loc["2019-01-04", "eth_gbp"] == pytest.approx(120.0 / 1.30)
    # Saturday carries Friday's fixing
    assert r.loc["2019-01-05", "fx_date"] == pd.Timestamp("2019-01-04")
    assert r.loc["2019-01-05", "eth_gbp"] == pytest.approx(130.0 / 1.30)
    # Sunday: no candles -> no rate, rather than a silent fill
    assert r.loc["2019-01-06", "n_hours"] == 0
    assert pd.isna(r.loc["2019-01-06", "eth_gbp"])


def test_add_gbp_uses_each_bets_own_day():
    rates = pd.Series([100.0, 200.0], index=pd.to_datetime(["2019-01-01", "2019-01-02"]))
    bets = pd.DataFrame(
        {
            "bet_time": pd.to_datetime(["2019-01-01 23:59", "2019-01-02 00:01"]),
            "bet_size": [1.0, 1.0],
            "payout_size": [0.0, 1.5],
        }
    )
    out = add_gbp(bets, rates)
    assert out["bet_size_gbp"].tolist() == [100.0, 200.0]
    assert out["net_loss_gbp"].tolist() == [100.0, -100.0]


def test_add_gbp_refuses_missing_days():
    rates = pd.Series([100.0], index=pd.to_datetime(["2019-01-01"]))
    bets = pd.DataFrame(
        {"bet_time": pd.to_datetime(["2019-01-02 10:00"]), "bet_size": [1.0], "payout_size": [0.0]}
    )
    with pytest.raises(ValueError, match="no ETH/GBP rate"):
        add_gbp(bets, rates)
