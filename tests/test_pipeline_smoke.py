"""Roda o pipeline inteiro com fontes falsas (sem internet) para checar a
montagem: colunas, fontes do alvo e junção das séries externas."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volds import build, sources  # noqa: E402
from volds.config import Config  # noqa: E402
from test_features import synth_ohlc  # noqa: E402


def test_build_dataset_offline(monkeypatch, tmp_path):
    cfg = Config(start="2010-01-01", stocks=["PETR4.SA"], indices={"^BVSP": ".BVSP"})
    n = 3000

    def fake_yahoo(tickers, start, end=None, refresh=False):
        return pd.concat([synth_ohlc(n, seed=i, ticker=t) for i, t in enumerate(tickers)])

    def fake_om(cfg):
        a = synth_ohlc(n, seed=0, ticker="^BVSP").set_index("date")
        from volds import estimators as est
        gk = est.garman_klass(a)
        rv = gk * np.exp(np.random.default_rng(3).normal(-0.2, 0.3, n))
        return pd.DataFrame({"date": a.index[:2000], "om_symbol": ".BVSP", "rv5": rv.values[:2000]})

    def fake_macro(cfg, refresh=False):
        d = pd.bdate_range("2019-12-01", periods=n + 40)
        return pd.DataFrame({"selic_diaria": 0.04, "selic_meta": 10.0,
                             "usdbrl_ptax": 4 * np.exp(np.cumsum(np.full(len(d), 1e-4)))}, index=d)

    def fake_quotas(cfg, refresh=False):
        d = pd.bdate_range("2020-01-01", periods=600)
        q = 1 + np.cumsum(np.random.default_rng(5).normal(0, 0.005, 600))
        return pd.DataFrame({"cnpj": "00.000.000/0001-00", "date": d, "quota": q,
                             "pl": 1e9, "cotistas": 1000})

    monkeypatch.setattr(sources, "yahoo_ohlc", fake_yahoo)
    monkeypatch.setattr(sources, "oxford_man", fake_om)
    monkeypatch.setattr(sources, "macro_sgs", fake_macro)
    monkeypatch.setattr(sources, "cvm_fund_quotas", fake_quotas)
    monkeypatch.setattr(sources, "cvm_fund_names",
                        lambda refresh=False: pd.DataFrame(columns=["cnpj", "fund_name", "fund_class"]))
    monkeypatch.setattr(sources, "ibov_vix", lambda cfg: None)

    panel, report = build.build_dataset(cfg)
    assert set(panel["asset_type"]) == {"index", "stock", "fund"}
    srcs = set(panel["target_source"].dropna())
    assert {"oxford_man_rv5", "gk_calibrated", "gk", "ret_sq_daily"} <= srcs
    for c in ["har_d", "log_har_w", "var_gk", "vix", "usdbrl_vol_21d", "y_logvar_m22"]:
        assert c in panel.columns
    assert report["calibration"]["^BVSP"]["metrics_in_sample_gk"]["corr_log"] > 0.5
