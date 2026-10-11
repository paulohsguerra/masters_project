"""Daily ETH -> GBP conversion rates, so money thresholds can be set in pounds.

UK regulatory money figures are in GBP (e.g. "losing more than £500 per month",
ABSG 2021 [#1]), but every stake and payout in the Scholten data is in ETH, and
ETH/GBP moved a lot over Aug 2018 - Mar 2020. Each bet is therefore converted
at the rate *of its own UTC day*, not at one rate for the whole period.

Rate for UTC day D:

    eth_gbp(D) = mean ETH/USD over D  /  USD per GBP on D

* ETH/USD: the mean of the 24 hourly closing prices on Coinbase's ETH-USD
  market (public candles API, no key). A time-weighted daily average, because
  bets happen at any time of day. ``n_hours`` records how many hourly candles
  the day had; Coinbase omits an hour with no trades.
* USD per GBP: Bank of England series XUDLUSS (spot rate, 4 pm London). Days
  with no fixing (weekends, UK bank holidays) take the last earlier fixing;
  ``fx_date`` records which one was used.

Why two legs rather than a direct ETH/GBP market: ETH-USD was the deepest fiat
market for ETH at the time, and the GBP leg then comes from the UK's official
source. Coinbase's direct ETH-GBP market only opened in late 2018 and was much
thinner. ``--check`` compares the two where they overlap.

Output: ``data/external/eth_gbp_daily.csv``, one row per UTC day.

Usage:
    python -m src.data.eth_gbp            # fetch and write the rates file
    python -m src.data.eth_gbp --check    # also compare with Coinbase ETH-GBP
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RATES_PATH = PROJECT_ROOT / "data" / "external" / "eth_gbp_daily.csv"

# The cleaned data runs from 2018-08-04 to 2020-03-09 (UTC), with a margin.
START = "2018-08-01"
END = "2020-03-15"

COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/{product}/candles"
BOE_CSV = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
    "?csv.x=yes&Datefrom={start}&Dateto={end}&SeriesCodes=XUDLUSS"
    "&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
)
# The Bank of England site rejects requests without a browser-like agent.
USER_AGENT = "Mozilla/5.0 (masters_project; ETH/GBP daily rates)"
HOUR = pd.Timedelta(hours=1)
MAX_CANDLES = 300  # Coinbase limit per request


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_hourly(product: str, start: str, end: str) -> pd.DataFrame:
    """Coinbase hourly candles for ``product`` with ``start <= time < end`` (UTC)."""
    rows = []
    t, stop = pd.Timestamp(start), pd.Timestamp(end)
    while t < stop:
        t_next = min(t + MAX_CANDLES * HOUR, stop)
        url = COINBASE_CANDLES.format(product=product) + (
            f"?granularity=3600&start={t.isoformat()}Z&end={(t_next - HOUR).isoformat()}Z"
        )
        rows += json.loads(_get(url))
        t = t_next
        time.sleep(0.2)  # public rate limit is 10 requests/s
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def fetch_usd_per_gbp(start: str, end: str) -> pd.Series:
    """Bank of England XUDLUSS (US$ per £1), indexed by date. Starts 10 days
    early so a weekend at ``start`` still has an earlier fixing to carry."""
    fmt = "%d/%b/%Y"
    s = (pd.Timestamp(start) - pd.Timedelta(days=10)).strftime(fmt)
    e = pd.Timestamp(end).strftime(fmt)
    df = pd.read_csv(io.BytesIO(_get(BOE_CSV.format(start=s, end=e))))
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d %b %Y")
    return df.set_index("DATE")["XUDLUSS"].rename("usd_per_gbp").sort_index()


def daily_mean(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean hourly close and number of hourly candles per UTC day."""
    g = hourly.groupby(hourly["time"].dt.normalize().rename("date"))["close"]
    return pd.DataFrame({"mean": g.mean(), "n_hours": g.size()})


def daily_rates(hourly: pd.DataFrame, usd_per_gbp: pd.Series, start: str, end: str) -> pd.DataFrame:
    """One row per UTC day in ``start <= date < end``: the daily mean ETH/USD,
    the USD-per-GBP fixing in force that day, and their ratio ``eth_gbp``."""
    days = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="D", name="date")
    eth = daily_mean(hourly).reindex(days)
    fx = usd_per_gbp.sort_index()
    fx_date = pd.Series(fx.index, index=fx.index).reindex(days, method="ffill")

    out = pd.DataFrame(
        {
            "eth_usd": eth["mean"],
            "n_hours": eth["n_hours"].fillna(0).astype("int64"),
            "usd_per_gbp": fx.reindex(days, method="ffill"),
            "fx_date": fx_date,
        }
    )
    out["eth_gbp"] = out["eth_usd"] / out["usd_per_gbp"]
    return out.reset_index()


def load_rates(path: Path = RATES_PATH) -> pd.Series:
    """``eth_gbp`` by UTC date, from the file this module writes."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run `python -m src.data.eth_gbp` first")
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["eth_gbp"]


def add_gbp(bets: pd.DataFrame, rates: pd.Series | None = None) -> pd.DataFrame:
    """Add ``eth_gbp``, ``bet_size_gbp``, ``payout_size_gbp`` and ``net_loss_gbp``.

    Stake and payout are both converted at the rate of the bet's UTC day
    (``bet_time``; ``payout_time`` is unreliable, see ``features/common.py``).
    Raises if any bet falls on a day without a rate.
    """
    rates = load_rates() if rates is None else rates
    rate = bets["bet_time"].dt.normalize().map(rates)
    if rate.isna().any():
        missing = sorted(bets.loc[rate.isna(), "bet_time"].dt.date.unique())
        raise ValueError(f"no ETH/GBP rate for {len(missing)} day(s), e.g. {missing[:5]}")
    out = bets.assign(eth_gbp=rate.to_numpy())
    out["bet_size_gbp"] = out["bet_size"] * out["eth_gbp"]
    out["payout_size_gbp"] = out["payout_size"] * out["eth_gbp"]
    out["net_loss_gbp"] = out["bet_size_gbp"] - out["payout_size_gbp"]
    return out


def check_against_direct(rates: pd.DataFrame, start: str, end: str) -> dict:
    """Compare the derived rate with Coinbase's direct ETH-GBP market."""
    direct = daily_mean(fetch_hourly("ETH-GBP", start, end))["mean"].rename("direct")
    both = rates.set_index("date").join(direct, how="inner").dropna(subset=["direct"])
    rel = (both["eth_gbp"] / both["direct"] - 1).abs()
    return {
        "overlap_days": int(len(both)),
        "first_overlap_day": str(both.index.min().date()),
        "median_abs_pct_diff": round(float(rel.median() * 100), 3),
        "p95_abs_pct_diff": round(float(rel.quantile(0.95) * 100), 3),
        "max_abs_pct_diff": round(float(rel.max() * 100), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END, help="exclusive")
    ap.add_argument("--out", default=str(RATES_PATH))
    ap.add_argument("--check", action="store_true", help="compare with Coinbase ETH-GBP")
    args = ap.parse_args()

    print(f"Coinbase ETH-USD hourly candles {args.start} .. {args.end} ...")
    hourly = fetch_hourly("ETH-USD", args.start, args.end)
    print("Bank of England XUDLUSS ...")
    fx = fetch_usd_per_gbp(args.start, args.end)
    rates = daily_rates(hourly, fx, args.start, args.end)

    if rates["eth_gbp"].isna().any():
        print(f"WARNING: no rate on {rates['eth_gbp'].isna().sum()} day(s)")
    print(
        f"  {len(rates)} days | hours/day min {rates['n_hours'].min()} | "
        f"ETH/GBP {rates['eth_gbp'].min():.2f} .. {rates['eth_gbp'].max():.2f}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out, index=False, date_format="%Y-%m-%d", float_format="%.6f")
    print(f"Wrote {out}")

    if args.check:
        print("Coinbase ETH-GBP hourly candles (cross-check) ...")
        print(json.dumps(check_against_direct(rates, args.start, args.end), indent=2))


if __name__ == "__main__":
    main()
