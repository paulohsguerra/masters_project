"""Build the player-level feature tables (Objective 1) into ``data/processed/``.

Reads ``data/interim/clean_bets.parquet`` and ``config/features.yaml``; writes:

    player_features.parquet      project features, one row per player
    auer_griffiths_2024.parquet  #3 replication inputs, player x period
    sandor_bako_2024.parquet     #14 replication inputs, sample x cohort player

plus ``reports/02_features_summary.json`` (cohort sizes per table and window).

Usage:
    python -m src.features.build
    python -m src.features.build --only sandor_bako_2024
"""
from __future__ import annotations

import argparse
import json

from src.features import auer_griffiths, player_features, sandor_bako
from src.features.common import PROCESSED_DIR, PROJECT_ROOT, index_bets, load_bets, load_config

TABLES = ["player_features", "auer_griffiths_2024", "sandor_bako_2024"]
SUMMARY = PROJECT_ROOT / "reports" / "02_features_summary.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=TABLES, nargs="+", default=TABLES)
    args = ap.parse_args()

    cfg = load_config()
    gap = cfg["session_gap_minutes"]
    bets = load_bets()
    print(f"bets: {len(bets):,} | players: {bets['player_id'].nunique():,}")

    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for name in args.only:
        if name == "player_features":
            pcfg = cfg["project"]
            indexed = index_bets(bets, gap, pcfg["day_definition"])
            table, report = player_features.build(indexed, pcfg)
        elif name == "auer_griffiths_2024":
            table, report = auer_griffiths.build(bets, cfg[name], gap)
        else:
            table, report = sandor_bako.build(bets, cfg[name])

        out = PROCESSED_DIR / f"{name}.parquet"
        table.to_parquet(out, index=False)
        summary[name] = report
        print(f"{name}: {len(table):,} rows x {table.shape[1]} cols -> {out.relative_to(PROJECT_ROOT)}")

    SUMMARY.write_text(json.dumps(summary, indent=2, default=str))
    print(f"summary -> {SUMMARY.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
