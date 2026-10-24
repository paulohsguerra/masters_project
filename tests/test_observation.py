"""Unit tests for src/features/observation on small hand-built tables."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.features import observation

CFG = {"min_session_bets": 3, "min_pairs": 4}


def aligned(rows, gbp_per_eth=100.0):
    """rows: (player, minutes since first bet, active day, window, bet ETH, payout ETH, win probability)."""
    df = pd.DataFrame(rows, columns=["player_id", "t_rel_minutes", "active_day", "window", "bet_size", "payout_size",
                                     "success_probability"])
    # One game, and each active day on its own date (sample day = active day).
    return df.assign(bet_size_gbp=df["bet_size"] * gbp_per_eth,
                     net_loss_gbp=(df["bet_size"] - df["payout_size"]) * gbp_per_eth,
                     sample_day=df["active_day"], provider="etheroll", game_type="roll")


def session(player, start, stakes, payouts=None, day=1, window="observation", step=1.0):
    payouts = payouts if payouts is not None else [0.0] * len(stakes)
    return [(player, start + i * step, day, window, s, p, 0.5) for i, (s, p) in enumerate(zip(stakes, payouts))]


def test_group_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 20), "x": rng.integers(0, 5, 60), "y": rng.normal(size=60)})
    got = observation.group_spearman(df, ["g"], "x", "y")
    for g, part in df.groupby("g"):
        assert got[g] == pytest.approx(spearmanr(part["x"], part["y"]).statistic)
    const = pd.DataFrame({"g": ["a"] * 4, "x": [1, 2, 3, 4], "y": [5.0] * 4})
    assert np.isnan(observation.group_spearman(const, ["g"], "x", "y")["a"])


def test_chase_within_is_the_mean_over_sessions_of_the_stake_trend():
    rows = (
        session("p", 0, [1, 2, 3, 4])            # rising: +1
        + session("p", 500, [4, 3, 2, 1])        # falling: -1 (new session after > 60 min)
        + session("p", 1000, [1, 1, 1])          # constant: undefined, ignored
        + session("p", 1500, [1, 5])             # too short: ignored
        + session("q", 0, [1, 1, 1, 1])          # only a constant session: undefined
    )
    obs = observation.observation_bets(aligned(rows), 60)
    m = observation.chase_within(obs, 3)
    assert m["p"] == pytest.approx(0.0)
    assert np.isnan(m.get("q", np.nan))


def test_chase_after_loss_sees_a_martingale_and_not_a_steady_stake():
    # Double after every loss, back to 1 after every win: stakes go up after losses.
    stakes = [1, 2, 4, 1, 2, 1, 2, 4, 8, 1]
    payouts = [0, 0, 8, 0, 4, 0, 0, 0, 16, 0]
    rows = session("m", 0, stakes, payouts)
    # Same stake whatever happens: no reaction (the change is always 0, so undefined).
    rows += session("s", 0, [3] * 10, [0, 6] * 5)
    m = observation.chase_after_loss(observation.observation_bets(aligned(rows), 60), 4)
    # Losses all return -1 and are all followed by a doubling; wins are followed by drops
    # of different sizes, so the ranks are not perfectly opposed: close to -1, not -1.
    assert m["m"] < -0.95
    assert np.isnan(m["s"])


def test_chase_after_loss_needs_enough_pairs():
    rows = session("p", 0, [1, 2, 4], [0, 0, 8])  # 2 pairs
    m = observation.chase_after_loss(observation.observation_bets(aligned(rows), 60), 4)
    assert np.isnan(m["p"])


def test_features_use_only_the_observation_window():
    rows = (
        session("p", 0, [1, 1], [2, 0], day=1)                           # day 1: 2 bets, one session of 1 min
        + session("p", 2000, [10, 10, 10, 10], [0, 0, 0, 0], day=2)      # day 2: 4 bets
        + session("p", 9000, [99] * 5, day=4, window="outcome")          # outcome: ignored
    )
    f = observation.features(aligned(rows), 60, CFG).loc["p"]
    assert f["bets_log10"] == pytest.approx(np.log10(6))
    assert f["bets_per_day_log10"] == pytest.approx(np.log10(3))
    assert f["sessions_per_day"] == pytest.approx(1.0)
    assert f["session_median_min_log10"] == pytest.approx(np.log10(1 + 2))  # sessions of 1 and 3 minutes
    assert f["stake_max_log10"] == pytest.approx(np.log10(1000))  # 10 ETH x 100; the 99 ETH bets are outcome
    assert f["stake_change_log10"] == pytest.approx(np.log10(1000) - np.log10(100))
    assert f["bets_change_log10"] == pytest.approx(np.log10(4) - np.log10(2))
    net = (2 - 2 + 40) * 100.0  # lost 1+1-2 on day 1, 40 on day 2 (ETH x 100)
    assert f["net_loss_slog10"] == pytest.approx(np.log10(1 + net))
    assert f["pwin_median"] == pytest.approx(50)
    assert f["chase_within_undefined"] == 1 and f["chase_within"] == 0  # the day-2 session has constant stakes
    assert list(observation.features(aligned(rows), 60, CFG).columns) == observation.FEATURES


def test_three_day_trend():
    daily = pd.DataFrame({1: [1, 5, 2, 3, 4.0], 2: [2, 4, 2, 3, np.nan], 3: [3, 1, 2, 9, np.nan]}, index=list("abcde"))
    t = observation.three_day_trend(daily)
    assert t["a"] == pytest.approx(1.0) and t["b"] == pytest.approx(-1.0)
    assert t["c"] == 0.0  # the same every day: no trend
    assert t["d"] == pytest.approx(spearmanr([1, 2, 3], [3, 3, 9]).statistic)  # a tie on days 1-2
    assert np.isnan(t["e"])  # fewer than three active days


def behaviour_rows(player, days, start=0):
    """Two bets on each of ``days`` (sample days), 5 minutes apart; active day k = k-th date."""
    rows = []
    for k, d in enumerate(days, 1):
        t0 = start + (d - 1) * 1440
        rows += [(player, t0, d, k, "observation", "etheroll", "roll", 0.1, 0.0, 0.5),
                 (player, t0 + 5, d, k, "observation", "dice2win" if k == 2 else "etheroll", "coinflip" if k == 2 else "roll",
                  0.4, 0.0, 0.5)]
    return rows


def test_behaviour_features():
    cols = ["player_id", "t_rel_minutes", "sample_day", "active_day", "window", "provider", "game_type", "bet_size",
            "payout_size", "success_probability"]
    rows = behaviour_rows("p", [1, 5, 6]) + behaviour_rows("two", [1, 2]) + [("solo", 0, 1, 1, "observation", "etheroll",
                                                                             "roll", 0.1, 0.0, 0.5)]
    obs = observation.observation_bets(pd.DataFrame(rows, columns=cols), 60)
    b = observation.behaviour(obs, 60)
    assert b.loc["p", "days_between_log10"] == pytest.approx(np.log10((4 + 1) / 2))
    assert b.loc["p", "frequency_increase"] == pytest.approx(np.log10(4 / 1))  # came back sooner the second time
    assert b.loc["p", "bets_trend"] == 0.0  # two bets every day
    assert b.loc["p", "n_games"] == 2
    assert b.loc["p", "stake_volatility"] == pytest.approx(np.std(np.log10([0.1, 0.4] * 3)))
    assert b.loc["p", "pace_log10"] == pytest.approx(np.log10(1 + 300))  # 5 minutes between bets
    assert b.loc["two", ["days_between_log10", "frequency_increase", "bets_trend"]].isna().all()
    assert b.loc["solo", "pace_log10"] == pytest.approx(np.log10(1 + 3600))  # single-bet sessions only
