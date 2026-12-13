import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volds import estimators as est  # noqa: E402
from volds import features as ft  # noqa: E402
from volds.build import build_market_asset, merge_external  # noqa: E402
from volds.config import Config  # noqa: E402


def synth_ohlc(n=400, seed=0, ticker="X"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    sig = 0.01 * np.exp(0.5 * np.sin(np.arange(n) / 30))
    c = 100 * np.exp(np.cumsum(rng.normal(0, sig)))
    o = c * np.exp(rng.normal(0, sig / 3))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, sig)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, sig)))
    return pd.DataFrame({"date": dates, "ticker": ticker, "open": o, "high": h,
                         "low": l, "close": c, "volume": 1.0})


def test_future_mean_matches_definition():
    s = pd.Series(np.arange(10, dtype=float))
    y = ft.future_mean(s, 3)
    assert y.iloc[0] == pytest.approx((1 + 2 + 3) / 3)
    assert y.iloc[6] == pytest.approx((7 + 8 + 9) / 3)
    assert y.iloc[7:].isna().all()


def test_estimators_nonnegative_and_cleaning():
    df = synth_ohlc().set_index("date")
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["low"]  # dia ruim
    df = est.clean_ohlc(df)
    assert np.isnan(df.iloc[5]["high"])
    for f in (est.parkinson, est.garman_klass):
        v = f(df).dropna()
        assert (v >= 0).all()


def test_calibration_recovers_params():
    rng = np.random.default_rng(1)
    px = pd.Series(np.exp(rng.normal(-9, 1, 3000)))
    rv = np.exp(0.3 + 0.9 * np.log(px) + rng.normal(0, 0.2, 3000))
    p = ft.fit_calibration(pd.Series(rv), px)
    assert p["a"] == pytest.approx(0.3, abs=0.1)
    assert p["b"] == pytest.approx(0.9, abs=0.02)


def test_no_leakage_features_ignore_the_future():
    """Muda os preços depois de t: features em t não podem mudar,
    e só as labels (que olham o futuro) podem."""
    cfg = Config()
    a = synth_ohlc()
    b = a.copy()
    t = 300
    b.loc[t + 1:, ["open", "high", "low", "close"]] *= np.exp(
        np.random.default_rng(9).normal(0, 0.05, (len(b) - t - 1, 1)))
    b.loc[t + 1:, "high"] *= 1.03
    fa = build_market_asset(a, "X", "stock", cfg).set_index("date")
    fb = build_market_asset(b, "X", "stock", cfg).set_index("date")
    feat_cols = [c for c in fa.columns if not c.startswith("y_")
                 and fa[c].dtype.kind == "f"]
    pd.testing.assert_series_equal(fa.iloc[t][feat_cols], fb.iloc[t][feat_cols], check_names=False)
    label_cols = [c for c in fa.columns if c.startswith("y_var")]
    assert not np.allclose(fa.iloc[t][label_cols].astype(float), fb.iloc[t][label_cols].astype(float))


def test_merge_external_strict_uses_only_past():
    panel = pd.DataFrame({"date": pd.to_datetime(["2021-01-04", "2021-01-05"]), "asset_id": "X"})
    ext = pd.DataFrame({"vix": [10.0, 20.0]},
                       index=pd.to_datetime(["2021-01-04", "2021-01-05"]))
    m = merge_external(panel, ext, strict=True)
    assert np.isnan(m["vix"].iloc[0]) and m["vix"].iloc[1] == 10.0
    m2 = merge_external(panel, ext, strict=False)
    assert m2["vix"].tolist() == [10.0, 20.0]


def test_index_target_splices_rv_then_proxy():
    cfg = Config()
    a = synth_ohlc(ticker="^BVSP")
    gk = est.garman_klass(a.set_index("date"))
    om = pd.DataFrame({"date": a["date"][:200], "om_symbol": ".BVSP",
                       "rv5": (gk.values[:200] * 0.8)})
    calib = ft.fit_calibration(om.set_index("date")["rv5"], gk)
    out = build_market_asset(a, "^BVSP", "index", cfg, om=om, calib=calib)
    assert (out["target_source"][:200] == "oxford_man_rv5").all()
    assert (out["target_source"][200:] == "gk_calibrated").all()
    assert out["target_var"].iloc[250] == pytest.approx(out["var_gk_cal"].iloc[250])
