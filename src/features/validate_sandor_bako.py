"""Check ``sandor_bako.py`` against the authors' published numbers.

Runs the replication on the authors' own SatoshiDice data and compares the
sample sizes with Table 1 and the cohort size and retention with Table 3 of
Sándor & Bakó (2024). Agreement means the windowing, inclusion rules and
day indexing match the paper; it does not test the Ethereum mapping.

Data: Zenodo 10.5281/zenodo.5600259 (five ``satoshidice_bets_matched__*.csv``
files), placed in ``data/external/sandor_bako_2024/`` (gitignored).

Usage:
    python -m src.features.validate_sandor_bako [--data-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import sandor_bako
from src.features.common import PROJECT_ROOT, load_config

DATA_DIR = PROJECT_ROOT / "data" / "external" / "sandor_bako_2024"

# SatoshiDice odds -> win probability (%), from the authors' Rmd (game table
# scraped from the 2013 web archive).
PWIN = {
    1.004: 97.6563, 1.071: 91.5527, 1.147: 85.4492, 1.235: 79.3457, 1.338: 73.2422,
    1.957: 50.0, 2.004: 48.8281, 2.67: 36.6211, 4.003: 24.4141, 5.335: 18.3105,
    8.0: 12.207, 10.666: 9.1553, 15.996: 6.1035, 21.326: 4.5776, 31.987: 3.0518,
    42.647: 2.2888, 63.968: 1.5259, 124.933: 0.7813, 249.861: 0.3906, 499.717: 0.1953,
    999.429: 0.0977, 1998.853: 0.0488, 3997.701: 0.0244, 7995.397: 0.0122,
    15990.789: 0.0061, 31981.573: 0.0031, 64000.0: 0.0015,
}

# Published values: Table 1 (bets, users, BTC volume, median bet) and Table 3
# (cohort N, retention prevalence, rounded to whole percent).
PUBLISHED = {
    "A": ("2012-05-02", 119_399, 1002, 46_649, 0.04, 445, 0.34),
    "B": ("2012-09-17", 129_265, 2114, 85_280, 0.06, 1200, 0.18),
    "C": ("2012-12-17", 252_301, 3405, 407_140, 0.04, 1837, 0.14),
    "D": ("2013-05-04", 329_155, 3432, 100_430, 0.02, 2263, 0.30),
    "E": ("2013-09-11", 86_520, 1400, 62_920, 0.03, 741, 0.35),
}


def load_satoshidice(path: Path) -> pd.DataFrame:
    """Map one authors' CSV onto the bets schema used by ``sandor_bako``."""
    raw = pd.read_csv(path).iloc[:, 1:].dropna()  # code step: drop_na()
    pwin = raw["odds"].round(3).map(PWIN)
    if pwin.isna().any():
        raise ValueError(f"{path.name}: {pwin.isna().sum()} bets with unknown odds")
    return pd.DataFrame(
        {
            "player_id": raw["userID"].astype("int64").astype(str),
            "bet_time": pd.to_datetime(raw["time_bet"], unit="s"),
            "bet_size": raw["bet_value"] * 1e-8,
            "payout_size": raw["answer_value"] * 1e-8,
            "success_probability": pwin / 100,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    # The code's settings, with the code's -5 fill for log10 BTC bets.
    cfg = load_config()["sandor_bako_2024"] | {"samples": {}}
    cfg["prediction_fill"] = cfg["prediction_fill"] | {"bet_max_log10": -5, "bet_mean_log10": -5}

    rows = []
    for name, (start, bets_p, users_p, vol_p, med_p, n_p, ret_p) in PUBLISHED.items():
        path = next(args.data_dir.glob(f"satoshidice_bets_matched__{start}_to_*.csv"))
        _, r = sandor_bako.build_sample(load_satoshidice(path), pd.Timestamp(start), cfg)
        rows.append(
            {
                "sample": name,
                "bets": f"{r['bets']:,} / {bets_p:,}",
                "users": f"{r['users']} / {users_p}",
                "volume_btc": f"{r['volume']:,.0f} / {vol_p:,}",
                "median_bet": f"{r['median_bet']:.2f} / {med_p}",
                "cohort_N": f"{r['cohort_n']} / {n_p}",
                "retention": f"{r['retention_rate']:.1%} / {ret_p:.0%}",
                "match": r["bets"] == bets_p
                and r["users"] == users_p
                and r["cohort_n"] == n_p
                and np.isclose(round(r["retention_rate"], 2), ret_p),
            }
        )
    out = pd.DataFrame(rows)
    print("replication / published (Sándor & Bakó 2024, Tables 1 and 3)")
    print(out.to_string(index=False))
    if not out["match"].all():
        raise SystemExit("mismatch with published values")


if __name__ == "__main__":
    main()
