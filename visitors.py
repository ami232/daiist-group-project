"""Museum attendance signals used to infer and to project exhibition visitors.

Source: the Prado's official monthly attendance (data/visitors/prado_visitas_mensuales.csv),
split into four ticket buckets: general, reduced, "otros precios" (other prices) and free.
No bucket corresponds to temporary exhibitions (the general ticket includes them), so
exhibition visitors have to be inferred. This module gives the three ingredients:

  daily_traffic()   average visitors per day for every month (the "foot traffic" an
                    exhibition is exposed to while it is open), with months after the
                    last complete one projected from the same month a year earlier ×
                    the trailing 12-month growth.
  irregular()       the multiplicative residual of a series after removing trend
                    (centred 12-month moving average) and the seasonal index
                    (ratio-to-moving-average, estimated outside the COVID months).
                    > 1 means the month was busier than its season and trend predict:
                    the "lift" signal (total) and the "otros precios spike" signal.
  exposure()        sum of daily traffic over an exhibition's open days, plus the mean
                    lift / otros-spike over those days.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MONTHLY = ROOT / "data" / "visitors" / "prado_visitas_mensuales.csv"
BUCKETS = ["entrada_general", "entrada_reducida", "entrada_otros_precios", "entrada_gratuita", "total"]
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-01"))   # inclusive months left out of seasonal fits


@lru_cache(maxsize=1)
def monthly() -> pd.DataFrame:
    m = pd.read_csv(MONTHLY, parse_dates=["fecha"]).set_index("fecha").sort_index()
    m["days"] = m.index.days_in_month
    return m


def _complete() -> pd.DataFrame:
    m = monthly()
    return m[m["mes_completo"].astype(str).str.upper() == "TRUE"]


def in_covid(ts) -> bool:
    return COVID[0] <= pd.Timestamp(ts) <= COVID[1]


def irregular(col: str = "total") -> pd.Series:
    """Ratio of each month to trend × seasonal index (1.0 = as expected)."""
    m = _complete()
    y = (m[col] / m["days"]).astype(float).replace(0, np.nan)      # per day: months differ in length
    trend = y.rolling(12, center=True, min_periods=12).mean().rolling(2, center=True).mean().shift(-1)
    # edges (last/first 6 months): carry the trend from a 12-month trailing/leading mean
    trend = trend.fillna(y.rolling(12, min_periods=6).mean()).fillna(y[::-1].rolling(12, min_periods=6).mean()[::-1])
    ratio = y / trend
    ok = ~pd.Series([in_covid(t) for t in ratio.index], index=ratio.index)
    seas = ratio[ok].groupby(ratio[ok].index.month).median()
    seas = seas / seas.mean()
    return (ratio / ratio.index.month.map(seas).to_numpy()).rename(f"irr_{col}")


@lru_cache(maxsize=1)
def daily_traffic() -> pd.Series:
    """Visitors per day by month start, projected 24 months past the last complete month."""
    m = _complete()
    d = (m["total"] / m["days"]).astype(float)
    last = d.index.max()
    growth = m["total"].iloc[-12:].sum() / m["total"].iloc[-24:-12].sum()
    growth = float(np.clip(growth, 0.9, 1.1))
    future = pd.date_range(last + pd.offsets.MonthBegin(1), periods=24, freq="MS")
    for t in future:
        d.loc[t] = d.loc[t - pd.DateOffset(years=1)] * growth
    return d.sort_index()


def _days_by_month(start, end) -> pd.Series:
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    return pd.Series(1, index=days).groupby(days.to_period("M").to_timestamp()).sum()


def exposure(start, end) -> dict:
    """Foot traffic and mean lift signals over an exhibition's open days."""
    if pd.isna(start) or pd.isna(end) or pd.Timestamp(end) < pd.Timestamp(start):
        return {"open_days": np.nan, "traffic": np.nan, "lift_total": np.nan,
                "lift_otros": np.nan, "lift_general": np.nan, "covid_share": np.nan}
    dm = _days_by_month(start, end)
    traffic = daily_traffic().reindex(dm.index)
    irr = {k: irregular(c).reindex(dm.index) for k, c in
           [("lift_total", "total"), ("lift_otros", "entrada_otros_precios"), ("lift_general", "entrada_general")]}
    out = {"open_days": int(dm.sum()), "traffic": float((traffic * dm).sum())}
    for k, s in irr.items():
        w = dm[s.notna()]
        out[k] = float((s.dropna() * w).sum() / w.sum()) if w.sum() else np.nan
    out["covid_share"] = float(dm[[in_covid(t) for t in dm.index]].sum() / dm.sum())
    return out


def projected_traffic(days: int = 90, start=None) -> float:
    """Museum visitors expected over the next `days` days (for a proposed exhibition)."""
    d = daily_traffic()
    start = pd.Timestamp(start) if start is not None else _complete().index.max() + pd.offsets.MonthBegin(1)
    dm = _days_by_month(start, start + pd.Timedelta(days=days - 1))
    return float((d.reindex(dm.index).ffill() * dm).sum())
