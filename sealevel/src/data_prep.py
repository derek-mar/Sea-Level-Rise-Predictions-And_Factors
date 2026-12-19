"""Build one annual, global dataset of sea level and its candidate drivers.

Run from the repo root:  python src/data_prep.py
Writes data/processed/sea_level_features.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "sea_level_features.csv"


def load_sea_level():
    """EPA series: CSIRO reconstruction (1880-2013) + NOAA satellite (1993-2023), in inches.

    NOAA is shifted onto the CSIRO baseline using the mean gap over the 1993-2013
    overlap, then CSIRO is used through 2013 and adjusted NOAA after that.
    """
    s = pd.read_csv(RAW / "epa-sea-level.csv").set_index("Year")
    csiro = s["CSIRO Adjusted Sea Level"]
    noaa = s["NOAA Adjusted Sea Level"]
    overlap = csiro.notna() & noaa.notna()
    offset = (csiro[overlap] - noaa[overlap]).mean()
    noaa_adj = noaa + offset
    sea = csiro.where(csiro.notna(), noaa_adj)
    return sea.rename("sea_level_in"), offset


def load_temperature():
    t = pd.read_csv(RAW / "annual.csv")
    t = t[t.Source == "GISTEMP"].set_index("Year")["Mean"]
    return t.rename("temp_anomaly_c")  # deg C vs 1951-1980


def load_emissions():
    d = pd.read_csv(RAW / "owid-co2-data.csv")
    w = d[d.country == "World"].set_index("year")
    cols = {
        "cumulative_coal_co2": "cum_coal_co2",
        "cumulative_oil_co2": "cum_oil_co2",
        "cumulative_gas_co2": "cum_gas_co2",
        "cumulative_cement_co2": "cum_cement_co2",
        "cumulative_luc_co2": "cum_landuse_co2",
        "methane": "methane",
        "nitrous_oxide": "nitrous_oxide",
        "population": "population",
    }
    w = w[list(cols)].rename(columns=cols)
    # emissions are MtCO2 / MtCO2e -> convert to Gt to keep numbers readable
    for c in ["cum_coal_co2", "cum_oil_co2", "cum_gas_co2", "cum_cement_co2",
              "cum_landuse_co2", "methane", "nitrous_oxide"]:
        w[c] = w[c] / 1000
    w["population"] = w["population"] / 1e9  # billions
    w.index.name = "Year"
    return w


def load_modern():
    co2 = pd.read_csv(RAW / "co2-annmean-mlo.csv").set_index("Year")["Mean"].rename("co2_ppm")
    gl = pd.read_csv(RAW / "glaciers.csv").set_index("Year")["Mean cumulative mass balance"]
    return pd.concat([co2, gl.rename("glacier_mass_balance_m")], axis=1)


def build():
    sea, offset = load_sea_level()
    df = pd.concat([sea, load_temperature(), load_emissions(), load_modern()], axis=1)
    df.index.name = "Year"
    df = df.loc[1880:2023]
    df = df[df.sea_level_in.notna()]
    df["cum_gas_co2"] = df["cum_gas_co2"].fillna(0)  # no gas use recorded before 1882
    # smoothed temperature (sea level responds to warming that builds up over years)
    df["temp_10yr_avg_c"] = df["temp_anomaly_c"].rolling(10, min_periods=5).mean()
    df["sea_level_change_in"] = df["sea_level_in"].diff()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    return df, offset


if __name__ == "__main__":
    df, offset = build()
    print(f"NOAA offset applied: {offset:.3f} in")
    print(df.shape, df.index.min(), df.index.max())
    print(df.isna().sum())
