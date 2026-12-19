"""Modeling helpers shared by the notebooks."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sea_level_features.csv"
FIGS = ROOT / "figures"

TARGET = "sea_level_in"

# Long-run feature set, available 1880-2023
FULL_FEATURES = [
    "temp_anomaly_c", "temp_10yr_avg_c",
    "cum_coal_co2", "cum_oil_co2", "cum_gas_co2", "cum_cement_co2", "cum_landuse_co2",
    "methane", "nitrous_oxide", "population",
]
# Extra measurements that only exist from the late 1950s
MODERN_FEATURES = FULL_FEATURES + ["co2_ppm", "glacier_mass_balance_m"]

LABELS = {
    "temp_anomaly_c": "Global temp anomaly (°C)",
    "temp_10yr_avg_c": "10-yr avg temp anomaly (°C)",
    "cum_coal_co2": "Cumulative coal CO2 (Gt)",
    "cum_oil_co2": "Cumulative oil CO2 (Gt)",
    "cum_gas_co2": "Cumulative gas CO2 (Gt)",
    "cum_cement_co2": "Cumulative cement CO2 (Gt)",
    "cum_landuse_co2": "Cumulative land-use CO2 (Gt)",
    "methane": "Methane emissions (Gt CO2e/yr)",
    "nitrous_oxide": "N2O emissions (Gt CO2e/yr)",
    "population": "Population (billions)",
    "co2_ppm": "Atmospheric CO2 (ppm)",
    "glacier_mass_balance_m": "Glacier mass balance (m w.e.)",
}


def load(features, start=None, end=None):
    df = pd.read_csv(DATA, index_col="Year")
    df = df.loc[start:end, features + [TARGET]].dropna()
    return df


def time_split(df, test_start):
    train, test = df.loc[: test_start - 1], df.loc[test_start:]
    return train, test


def get_models(random_state=42):
    cv = TimeSeriesSplit(n_splits=5)
    return {
        "Baseline: temperature only (OLS)": ("temp_only", make_pipeline(StandardScaler(), LinearRegression())),
        "Linear regression (all features)": ("all", make_pipeline(StandardScaler(), LinearRegression())),
        "Ridge": ("all", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 50), cv=cv))),
        "Lasso": ("all", make_pipeline(StandardScaler(), LassoCV(cv=cv, max_iter=50000, random_state=random_state))),
        "Random forest": ("all", RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=random_state)),
        "Gradient boosting": ("all", GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=random_state)),
    }


def score(y_true, y_pred):
    return {
        "MAE (in)": mean_absolute_error(y_true, y_pred),
        "RMSE (in)": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def fit_and_score(df, features, test_start, temp_col="temp_10yr_avg_c"):
    """Fit every model on years before test_start, score on test_start onward."""
    train, test = time_split(df, test_start)
    rows, preds, fitted = [], {}, {}
    for name, (fset, model) in get_models().items():
        cols = [temp_col] if fset == "temp_only" else features
        model.fit(train[cols], train[TARGET])
        p_tr, p_te = model.predict(train[cols]), model.predict(test[cols])
        r = {"model": name, **{f"train {k}": v for k, v in score(train[TARGET], p_tr).items()},
             **{f"test {k}": v for k, v in score(test[TARGET], p_te).items()}}
        rows.append(r)
        preds[name] = pd.Series(np.r_[p_tr, p_te], index=df.index)
        fitted[name] = (model, cols)
    return pd.DataFrame(rows).set_index("model"), preds, fitted


def perm_importance(model, X, y, n_repeats=50, random_state=42):
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state,
                               scoring="neg_mean_absolute_error")
    return pd.DataFrame({"importance": r.importances_mean, "std": r.importances_std},
                        index=X.columns).sort_values("importance", ascending=False)


def standardized_coefs(pipe, cols):
    est = pipe[-1]
    return pd.Series(est.coef_, index=cols).sort_values(key=abs, ascending=False)


def vif(df, cols):
    """Variance inflation factor: 1 / (1 - R^2) from regressing each column on the others."""
    out = {}
    for c in cols:
        others = [o for o in cols if o != c]
        r2 = LinearRegression().fit(df[others], df[c]).score(df[others], df[c])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out).sort_values(ascending=False)
