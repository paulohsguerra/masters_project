"""Load and clean the raw Scholten, Zendle & Walker (2020) crypto-gambling data.

Raw layout: seven ``raw_data_part_*.csv`` files under ``data/raw/`` (one row per
settled bet). This module concatenates them, parses types, and removes the
machine-generated FCK coin-flip activity before analysis.

Cleaning rule (following the authors' own notebook, ``scholten2020.ipynb``):
    "human players are non-fck_flip players"
i.e. players who ever placed a bet with ``provider == 'fck'`` and
``game_type == 'coinflip'`` are treated as bots/machine accounts and removed in
full. This is a *player-level* exclusion, not a row-level one. The alternative
(dropping only the FCK coin-flip *rows*) is available via ``mode='transactions'``
so the choice stays explicit and auditable. See ``cleaning_report.json`` for the
counts under whichever mode is used.

Usage:
    python -m src.data.clean               # player-level exclusion (default)
    python -m src.data.clean --mode transactions
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# Columns kept from the raw files. Hashes, block_number, betmask/modulo and the
# pre-formatted duration string are dropped: not needed for player-level
# behavioural features and they bloat memory.
USE_COLS = [
    "player_id",
    "provider",
    "game_type",
    "bet_size",
    "payout_size",
    "expected_payout",
    "success_probability",
    "bet_time",
    "payout_time",
]

DTYPES = {
    "player_id": "string",
    "provider": "category",
    "game_type": "category",
    "bet_size": "float64",
    "payout_size": "float64",
    "expected_payout": "float64",
    "success_probability": "float64",
}

MACHINE_PROVIDER = "fck"
MACHINE_GAME = "coinflip"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Concatenate the seven raw parts into one transaction-level frame."""
    parts = sorted(raw_dir.glob("raw_data_part_*.csv"))
    if not parts:
        raise FileNotFoundError(f"No raw_data_part_*.csv found in {raw_dir}")
    frames = [
        pd.read_csv(
            p,
            usecols=USE_COLS,
            dtype=DTYPES,
            parse_dates=["bet_time", "payout_time"],
        )
        for p in parts
    ]
    df = pd.concat(frames, ignore_index=True)
    return df


def fck_flip_player_ids(df: pd.DataFrame) -> set[str]:
    """Player ids that ever placed an FCK coin-flip bet (machine accounts)."""
    mask = (df["provider"] == MACHINE_PROVIDER) & (df["game_type"] == MACHINE_GAME)
    return set(df.loc[mask, "player_id"].unique())


def clean(df: pd.DataFrame, mode: str = "players") -> tuple[pd.DataFrame, dict]:
    """Remove machine-generated FCK coin-flip activity.

    mode='players'      drop every bet from any player who placed an FCK
                        coin-flip bet (authors' "human players" definition).
    mode='transactions' drop only the FCK coin-flip rows, keep the players.
    """
    if mode not in {"players", "transactions"}:
        raise ValueError("mode must be 'players' or 'transactions'")

    machine_players = fck_flip_player_ids(df)
    flip_mask = (df["provider"] == MACHINE_PROVIDER) & (df["game_type"] == MACHINE_GAME)

    if mode == "players":
        keep = ~df["player_id"].isin(machine_players)
    else:
        keep = ~flip_mask

    cleaned = df.loc[keep].copy()

    report = {
        "mode": mode,
        "raw_rows": int(len(df)),
        "raw_players": int(df["player_id"].nunique()),
        "fck_flip_rows": int(flip_mask.sum()),
        "fck_flip_players": int(len(machine_players)),
        "cleaned_rows": int(len(cleaned)),
        "cleaned_players": int(cleaned["player_id"].nunique()),
        "rows_removed": int(len(df) - len(cleaned)),
        "players_removed": int(df["player_id"].nunique() - cleaned["player_id"].nunique()),
        "provider_counts_cleaned": {
            str(k): int(v) for k, v in cleaned["provider"].value_counts().items()
        },
    }
    return cleaned, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["players", "transactions"], default="players")
    ap.add_argument("--out", default=str(INTERIM_DIR / "clean_bets.parquet"))
    args = ap.parse_args()

    print(f"Loading raw parts from {RAW_DIR} ...")
    df = load_raw()
    print(f"  raw: {len(df):,} rows, {df['player_id'].nunique():,} players")

    cleaned, report = clean(df, mode=args.mode)
    print(f"Cleaning mode='{args.mode}':")
    for k, v in report.items():
        if k != "provider_counts_cleaned":
            print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    print(f"  provider_counts_cleaned: {report['provider_counts_cleaned']}")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    cleaned.to_parquet(out_path, index=False)
    report_path = INTERIM_DIR / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path} and {report_path}")


if __name__ == "__main__":
    main()
