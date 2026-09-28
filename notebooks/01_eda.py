# %% [markdown]
# # 01 — Exploratory Data Analysis
#
# **Project:** Semi-supervised ML pipeline for problem gambling detection in
# online cryptocurrency gambling.
#
# This notebook profiles the cleaned Scholten, Zendle & Walker (2020) data to
# answer the three questions that shape the rest of the pipeline:
#
# 1. **Temporal coverage** — how long are players observed? (sets rolling-window
#    sizing and the forward-in-time CV split)
# 2. **Player sparsity** — how many bets per player? (sets a minimum-activity
#    threshold so features are meaningful)
# 3. **Positive-rate picture** — how skewed is behavioural intensity? (previews
#    the class imbalance that motivates PRAUC; labels do not exist yet, so this
#    is a *proxy*, not a true positive rate)
#
# Input: `data/interim/clean_bets.parquet` (machine-generated FCK coin-flip
# players already removed — see `src/data/clean.py`).

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10})

df = pd.read_parquet(ROOT / "data" / "interim" / "clean_bets.parquet")
report = json.loads((ROOT / "data" / "interim" / "cleaning_report.json").read_text())
print(f"cleaned bets: {len(df):,} | players: {df['player_id'].nunique():,}")
print("cleaning report:", json.dumps(report, indent=2))

# %% [markdown]
# ## 1. Dataset overview

# %%
overview = {
    "bets": len(df),
    "players": df["player_id"].nunique(),
    "providers": df["provider"].value_counts().to_dict(),
    "game_types": df["game_type"].value_counts().to_dict(),
    "bet_time_min": str(df["bet_time"].min()),
    "bet_time_max": str(df["bet_time"].max()),
    "span_days": (df["bet_time"].max() - df["bet_time"].min()).days,
}
print(json.dumps(overview, indent=2, default=str))

# %% [markdown]
# ## Player-level aggregation
#
# Everything downstream is per player, so build the base player frame here.

# %%
df["bet_date"] = df["bet_time"].dt.floor("D")
df["net_loss_bet"] = df["bet_size"] - df["payout_size"]  # +ve = player lost

g = df.groupby("player_id", observed=True)
players = pd.DataFrame(
    {
        "num_bets": g.size(),
        "first_bet": g["bet_time"].min(),
        "last_bet": g["bet_time"].max(),
        "n_active_days": g["bet_date"].nunique(),
        "total_wagered": g["bet_size"].sum(),
        "total_returned": g["payout_size"].sum(),
        "mean_bet_size": g["bet_size"].mean(),
        "std_bet_size": g["bet_size"].std(),
    }
)
players["active_span_days"] = (
    (players["last_bet"] - players["first_bet"]).dt.total_seconds() / 86400
)
players["bets_per_active_day"] = players["num_bets"] / players["n_active_days"]
players["net_loss"] = players["total_wagered"] - players["total_returned"]
# proportion of active days over the observed span (min span of 1 day)
players["active_day_proportion"] = players["n_active_days"] / players[
    "active_span_days"
].clip(lower=1).add(1)
print(players.describe(percentiles=[0.5, 0.9, 0.99]).T.to_string())

# %% [markdown]
# ## 2. Temporal coverage
#
# Drives (a) how big the rolling feature windows should be and (b) the
# forward-in-time train/test split for leakage-free CV.

# %%
span = players["active_span_days"]
active_days = players["n_active_days"]
print("active span (days) — quantiles:")
print(span.quantile([0.25, 0.5, 0.75, 0.9, 0.99]).round(2).to_string())
print(f"\nplayers active on a single day only: {(active_days == 1).mean():.1%}")
print(f"players with span >= 30 days: {(span >= 30).mean():.1%}")
print(f"players with span >= 90 days: {(span >= 90).mean():.1%}")

# provider activity timeline (weekly bet volume per provider)
fig, ax = plt.subplots(figsize=(9, 3.2))
weekly = (
    df.set_index("bet_time")
    .groupby("provider", observed=True)["bet_size"]
    .resample("W")
    .size()
    .rename("bets")
    .reset_index()
)
for prov, sub in weekly.groupby("provider", observed=True):
    ax.plot(sub["bet_time"], sub["bets"], label=prov, lw=1.3)
ax.set_title("Weekly bet volume by provider")
ax.set_ylabel("bets / week")
ax.legend(frameon=False)
fig.savefig(FIG / "provider_timeline.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(np.log10(span.clip(lower=0.01) + 1), bins=60, color="#3b6ea5")
ax.set_title("Player observation span")
ax.set_xlabel("log10(active_span_days + 1)")
ax.set_ylabel("players")
fig.savefig(FIG / "player_active_span_hist.png")
plt.close(fig)
print("saved provider_timeline.png, player_active_span_hist.png")

# %% [markdown]
# ## 3. Player sparsity
#
# Bets per player is extremely skewed. A minimum-activity threshold keeps the
# behavioural features (variability, rolling stats) meaningful.

# %%
nb = players["num_bets"].sort_values()
print("num_bets per player — quantiles:")
print(nb.quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(1).to_string())
for thr in (5, 10, 20, 30, 50):
    frac = (players["num_bets"] >= thr).mean()
    print(f"  players with >= {thr:>3} bets: {frac:6.1%}  (n={int((players['num_bets']>=thr).sum()):,})")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(np.log10(players["num_bets"]), bins=60, color="#3b6ea5")
axes[0].set_title("Bets per player (log10)")
axes[0].set_xlabel("log10(num_bets)")
axes[0].set_ylabel("players")
cdf = np.arange(1, len(nb) + 1) / len(nb)
axes[1].plot(nb.values, cdf, color="#a5533b")
axes[1].set_xscale("log")
axes[1].set_title("CDF of bets per player")
axes[1].set_xlabel("num_bets (log)")
axes[1].set_ylabel("cumulative fraction of players")
for thr in (10, 30):
    axes[1].axvline(thr, ls="--", lw=0.8, color="grey")
fig.savefig(FIG / "bets_per_player.png")
plt.close(fig)
print("saved bets_per_player.png")

# %% [markdown]
# ## 4. Monetary behaviour

# %%
print("bet_size (all bets) — quantiles:")
print(df["bet_size"].quantile([0.5, 0.9, 0.99, 0.999]).round(4).to_string())
print("\nnet_loss per player — quantiles:")
print(players["net_loss"].quantile([0.01, 0.5, 0.9, 0.99]).round(4).to_string())

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(np.log10(df["bet_size"].clip(lower=1e-6)), bins=80, color="#3b6ea5")
ax.set_title("Bet size distribution (log10)")
ax.set_xlabel("log10(bet_size)")
ax.set_ylabel("bets")
fig.savefig(FIG / "bet_size_hist.png")
plt.close(fig)
print("saved bet_size_hist.png")

# %% [markdown]
# ## 5. Positive-rate picture (proxy)
#
# There are **no labels yet** — they come from DBSCAN + rule-based thresholds in
# a later stage. To preview the class balance the classifier will face, look at
# intensity proxies among sufficiently-active players (>= 30 bets). A small,
# heavy tail here foreshadows severe imbalance and is exactly why PRAUC (not
# AUROC) is the primary metric.

# %%
active = players[players["num_bets"] >= 30].copy()
print(f"players with >= 30 bets: {len(active):,} of {len(players):,} "
      f"({len(active)/len(players):.1%})")

# crude high-intensity flag: top-decile on BOTH bets/active-day and net loss.
# NB: illustrative proxy only, NOT the modelling label.
hi_freq = active["bets_per_active_day"] >= active["bets_per_active_day"].quantile(0.9)
hi_loss = active["net_loss"] >= active["net_loss"].quantile(0.9)
proxy_positive = hi_freq & hi_loss
print(f"proxy high-intensity players (top-decile freq AND loss): "
      f"{proxy_positive.mean():.1%} of active players")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, col, title in zip(
    axes,
    ["bets_per_active_day", "net_loss", "active_day_proportion"],
    ["Bets per active day", "Net loss", "Active-day proportion"],
):
    vals = active[col]
    if col == "net_loss":
        ax.hist(np.sign(vals) * np.log10(np.abs(vals).clip(lower=1e-6)), bins=50,
                color="#4a7a4a")
        ax.set_xlabel("signed log10")
    else:
        ax.hist(vals.clip(upper=vals.quantile(0.99)), bins=50, color="#4a7a4a")
        ax.set_xlabel(col)
    ax.set_title(title)
fig.suptitle("Intensity proxies among active players (>= 30 bets)")
fig.savefig(FIG / "intensity_proxy.png")
plt.close(fig)
print("saved intensity_proxy.png")

# %% [markdown]
# ## 6. Takeaways for the pipeline
#
# - **Cleaning validated**: player-level FCK coin-flip removal reproduces the
#   proposal's exact 1,743,478 bets / 10,357 players.
# - **Sparsity is severe**: a large share of players have very few bets; a
#   minimum-activity threshold (candidate: >= 30 bets) is needed before
#   variability features are trustworthy. Document the threshold as a design
#   choice — it changes the eligible population.
# - **Temporal span is short for most players**: rolling windows must be sized to
#   the median active span; the CV split must be a real forward-in-time cut on
#   `bet_time`, not a random split.
# - **Heavy tails everywhere** (bets, stake, loss): confirms severe class
#   imbalance ahead → PRAUC over AUROC, and feature scaling before SVM/DBSCAN.
# - The intensity proxy is illustrative only; the real labels come from the
#   DBSCAN + rule-based stage.

# %%
summary = {
    "bets": int(len(df)),
    "players": int(df["player_id"].nunique()),
    "date_range": [str(df["bet_time"].min()), str(df["bet_time"].max())],
    "median_num_bets": float(players["num_bets"].median()),
    "median_active_span_days": float(players["active_span_days"].median()),
    "pct_single_active_day": float((players["n_active_days"] == 1).mean()),
    "pct_players_ge_30_bets": float((players["num_bets"] >= 30).mean()),
    "proxy_high_intensity_rate_active": float(proxy_positive.mean()),
}
(ROOT / "reports" / "01_eda_summary.json").write_text(json.dumps(summary, indent=2))
players.to_parquet(ROOT / "data" / "interim" / "player_base.parquet")
print("wrote reports/01_eda_summary.json and data/interim/player_base.parquet")
print(json.dumps(summary, indent=2))
