"""Shared data code for the O'Hare first-snowfall project."""
from pathlib import Path
import pandas as pd

URL = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries"
       "&stations=USW00094846&startDate=1959-01-01&endDate=2026-06-30"
       "&dataTypes=TMIN,TMAX,PRCP,SNOW&units=standard&format=csv")
CACHE = Path("ohare_daily.csv")

def load_daily():
    """Download daily NOAA records once, then reuse the saved copy."""
    if not CACHE.exists():
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE, parse_dates=["DATE"])

def build_seasons(df, first=1959, last=2025):
    """One row per season, plus September daily lows/highs as an array."""
    df = df.set_index("DATE").sort_index()
    rows, september = [], []
    for year in range(first, last + 1):
        sep = df.loc[f"{year}-09-01":f"{year}-09-30"]
        winter = df.loc[f"{year}-10-01":f"{year + 1}-05-31"]
        snow_days = winter.index[winter["SNOW"] >= 0.1]
        if len(sep) != 30 or len(snow_days) == 0:
            print(f"Skipping {year}: incomplete data")
            continue
        temps = sep[["TMIN", "TMAX"]].interpolate().bfill().ffill()
        september.append(temps.to_numpy(dtype="float32"))
        rows.append({
            "year": year,
            "mean_low": temps["TMIN"].mean(),
            "mean_high": temps["TMAX"].mean(),
            "late_sep_low": temps["TMIN"].iloc[-7:].mean(),
            "coldest_low": temps["TMIN"].min(),
            "sep_precip": sep["PRCP"].sum(),
            "days_to_snow": (snow_days[0] - pd.Timestamp(year, 10, 1)).days,
        })
    return pd.DataFrame(rows), september

FEATURES = ["mean_low", "mean_high", "late_sep_low", "coldest_low", "sep_precip"]
TEST_SEASONS = 13
