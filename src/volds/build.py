"""Monta o dataset final (painel longo: uma linha por ativo e data)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import estimators as est
from . import features as ft
from . import sources as src
from .config import DATA_PROCESSED, TRADING_DAYS, Config

ASSET_NAMES = {
    "^BVSP": "Ibovespa", "^GSPC": "S&P 500",
    "PETR4.SA": "Petrobras PN", "VALE3.SA": "Vale ON", "ITUB4.SA": "Itaú Unibanco PN",
    "BBDC4.SA": "Bradesco PN", "BBAS3.SA": "Banco do Brasil ON", "ABEV3.SA": "Ambev ON",
    "WEGE3.SA": "WEG ON", "B3SA3.SA": "B3 ON", "BOVA11.SA": "ETF BOVA11",
    "IVVB11.SA": "ETF IVVB11", "HGLG11.SA": "FII HGLG11", "KNRI11.SA": "FII KNRI11",
    "MXRF11.SA": "FII MXRF11",
}

# Corte para a calibração fora da amostra: ajusta até aqui e avalia depois.
CALIB_OOS_SPLIT = "2014-12-31"


# ---------------------------------------------------------------------------
# Ativos com OHLC (índices, ações, ETFs, FIIs)
# ---------------------------------------------------------------------------
def build_market_asset(ohlc: pd.DataFrame, ticker: str, asset_type: str, cfg: Config,
                       om: pd.DataFrame | None = None, calib: dict | None = None) -> pd.DataFrame:
    df = ohlc[ohlc["ticker"] == ticker].set_index("date").sort_index()
    df = est.clean_ohlc(df)
    out = pd.concat([ft.return_features(df["close"], df["open"]), ft.ohlc_features(df)], axis=1)
    out["var_cc"] = out["ret_sq"]

    if om is not None and calib is not None:
        # Índice com RV pronta: usa a RV da Oxford-Man enquanto ela existe e,
        # depois (ou em dias faltando), o Garman-Klass calibrado.
        rv = om.set_index("date")[cfg.oxford_man_measure].reindex(out.index)
        out["rv_oxford_man"] = rv
        out["var_gk_cal"] = ft.apply_calibration(out["var_gk"], calib)
        use_rv = rv.notna() & (rv > 0)
        out["target_var"] = out["var_gk_cal"].where(~use_rv, rv)
        out["target_source"] = np.where(use_rv, f"oxford_man_{cfg.oxford_man_measure}",
                                        np.where(out["var_gk_cal"].notna(), "gk_calibrated", None))
    else:
        # Sem RV pronta: o alvo é o Garman-Klass (proxy OHLC), sem calibração.
        out["target_var"] = out["var_gk"]
        out["target_source"] = np.where(out["var_gk"].notna(), "gk", None)

    out = pd.concat([out, ft.har_features(out["target_var"], "har"),
                     ft.rolling_vol(out["ret"]), ft.make_labels(out["target_var"], cfg.horizons)], axis=1)
    out["log_target_var"] = ft.safe_log(out["target_var"])
    out["target_vol_ann"] = np.sqrt(TRADING_DAYS * out["target_var"])
    out["volume"] = df["volume"]
    out.insert(0, "asset_type", asset_type)
    out.insert(0, "asset_name", ASSET_NAMES.get(ticker, ticker))
    out.insert(0, "asset_id", ticker)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Fundos (só cota diária: sem OHLC, sem intradiário)
# ---------------------------------------------------------------------------
def build_fund_asset(q: pd.DataFrame, cnpj: str, name: str | None, cfg: Config) -> pd.DataFrame:
    df = q[q["cnpj"] == cnpj].set_index("date").sort_index()
    df = df[df["quota"] > 0]
    out = ft.return_features(df["quota"])
    # Saltos absurdos na cota (>25% num dia) quase sempre são erro de cadastro
    # ou evento corporativo: viram NaN para não contaminar a vol.
    bad = out["ret"].abs() > 0.25
    out.loc[bad, ["ret", "ret_sq", "ret_abs", "ret_neg"]] = np.nan
    out["var_cc"] = out["ret_sq"]
    # Alvo dos fundos: retorno diário ao quadrado. É um proxy ruidoso da
    # variância do dia; a média em 5 ou 22 dias (labels w5/m22) é bem mais estável.
    out["target_var"] = out["ret_sq"]
    out["target_source"] = np.where(out["ret_sq"].notna(), "ret_sq_daily", None)
    out = pd.concat([out, ft.har_features(out["target_var"], "har"),
                     ft.rolling_vol(out["ret"], windows=(5, cfg.fund_vol_window, 63)),
                     ft.make_labels(out["target_var"], cfg.horizons)], axis=1)
    out["log_target_var"] = ft.safe_log(out["target_var"])
    out["target_vol_ann"] = np.sqrt(TRADING_DAYS * out["target_var"])
    out["fund_pl"] = df["pl"]
    out["fund_cotistas"] = df["cotistas"]
    out.insert(0, "asset_type", "fund")
    out.insert(0, "asset_name", name or cnpj)
    out.insert(0, "asset_id", cnpj)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Séries externas (macro, VIX)
# ---------------------------------------------------------------------------
def macro_features(macro: pd.DataFrame) -> pd.DataFrame:
    m = macro.copy().sort_index()
    out = pd.DataFrame(index=m.index)
    if "selic_meta" in m:
        out["selic_meta"] = m["selic_meta"].ffill()
        out["selic_meta_chg_63d"] = out["selic_meta"].diff(63)
    if "selic_diaria" in m:
        out["selic_aa"] = ((1 + m["selic_diaria"] / 100) ** 252 - 1) * 100
    if "usdbrl_ptax" in m:
        fx = m["usdbrl_ptax"].dropna()
        r = np.log(fx).diff()
        out["usdbrl_ret"] = r
        out["usdbrl_vol_21d"] = r.rolling(21, min_periods=17).std() * np.sqrt(TRADING_DAYS)
    return out


def implied_vol_features(close: pd.Series, prefix: str) -> pd.DataFrame:
    """Vol implícita (VIX e parecidos): índice em pontos de vol anual (%)."""
    c = close.dropna()
    return pd.DataFrame({
        prefix: c,
        f"log_{prefix}": np.log(c),
        f"{prefix}_chg_1d": np.log(c).diff(),
        # Em variância diária, mesma unidade da RV: (VIX/100)^2 / 252.
        f"{prefix}_var_daily": (c / 100) ** 2 / TRADING_DAYS,
    })


def merge_external(panel: pd.DataFrame, ext: pd.DataFrame, strict: bool) -> pd.DataFrame:
    """Junta séries externas no calendário de cada ativo usando só o passado.

    merge_asof pega, para cada data t do ativo, a observação externa mais
    recente com data <= t (ou < t se strict=True). Assim feriados diferentes
    entre Brasil e EUA não criam buracos, e nunca puxamos dado do futuro.
    """
    ext = ext.sort_index().rename_axis("date").reset_index()
    panel = panel.sort_values("date")
    # O pandas 3 guarda datas com resoluções diferentes (ms, us, ns) conforme a
    # fonte, e o merge_asof exige a mesma. Padronizamos em nanossegundos.
    ext["date"] = ext["date"].astype("datetime64[ns]")
    panel["date"] = panel["date"].astype("datetime64[ns]")
    merged = pd.merge_asof(panel, ext, on="date", direction="backward",
                           allow_exact_matches=not strict)
    return merged


# ---------------------------------------------------------------------------
# Orquestração
# ---------------------------------------------------------------------------
def calibrate_indices(ohlc: pd.DataFrame, om: pd.DataFrame, cfg: Config) -> dict:
    report = {}
    for yticker, osym in cfg.indices.items():
        df = est.clean_ohlc(ohlc[ohlc["ticker"] == yticker].set_index("date").sort_index())
        gk = est.garman_klass(df)
        pk = est.parkinson(df)
        rv = om[om["om_symbol"] == osym].set_index("date")[cfg.oxford_man_measure].reindex(df.index)
        full = ft.fit_calibration(rv, gk)
        overlap = rv.dropna().index
        split = pd.Timestamp(CALIB_OOS_SPLIT)
        if (overlap <= split).sum() < 500 or (overlap > split).sum() < 250:
            split = overlap[int(len(overlap) * 0.6)]  # amostra curta: 60% treino / 40% teste
        oos = ft.fit_calibration(rv, gk, train_end=str(split.date()))
        test = rv.index > split
        report[yticker] = {
            "params_full": full,
            "params_train": oos,
            "metrics_in_sample_gk": ft.calibration_metrics(rv, ft.apply_calibration(gk, full), gk),
            "metrics_out_of_sample_gk": ft.calibration_metrics(
                rv[test], ft.apply_calibration(gk[test], oos), gk[test]),
            "metrics_in_sample_parkinson": ft.calibration_metrics(
                rv, ft.apply_calibration(pk, ft.fit_calibration(rv, pk)), pk),
            "oos_split_date": str(split.date()),
            "oxford_man_last_date": str(overlap.max().date()),
        }
    return report


def build_dataset(cfg: Config, refresh: bool = False, with_funds: bool = True) -> tuple[pd.DataFrame, dict]:
    report: dict = {}
    tickers = list(cfg.indices) + cfg.stocks + (cfg.etfs + cfg.fiis if cfg.include_optional else [])
    ohlc = src.yahoo_ohlc(tickers + ["^VIX"], cfg.start, cfg.end, refresh)

    # 1) Oxford-Man + calibração
    om = src.oxford_man(cfg)
    calib = calibrate_indices(ohlc, om, cfg)
    report["calibration"] = calib

    # 2) Ativos de mercado
    parts = []
    for t in cfg.indices:
        parts.append(build_market_asset(ohlc, t, "index", cfg,
                                        om=om[om["om_symbol"] == cfg.indices[t]],
                                        calib=calib[t]["params_full"]))
    for t in cfg.stocks:
        parts.append(build_market_asset(ohlc, t, "stock", cfg))
    if cfg.include_optional:
        parts += [build_market_asset(ohlc, t, "etf", cfg) for t in cfg.etfs]
        parts += [build_market_asset(ohlc, t, "fii", cfg) for t in cfg.fiis]
    parts = [p for p in parts if len(p)]

    # 3) Fundos
    if with_funds:
        q = src.cvm_fund_quotas(cfg, refresh)
        names = src.cvm_fund_names(refresh).set_index("cnpj")
        for cnpj in q["cnpj"].unique():
            nm = names["fund_name"].get(cnpj) if len(names) else None
            parts.append(build_fund_asset(q, cnpj, nm, cfg))
        report["funds"] = sorted(q["cnpj"].unique().tolist())

    panel = pd.concat(parts, ignore_index=True)

    # 4) Externas: macro (mesmo dia), VIX (defasado), Ibovespa VIX (mesmo dia)
    panel = merge_external(panel, macro_features(src.macro_sgs(cfg, refresh)), strict=False)
    vix = ohlc[ohlc["ticker"] == "^VIX"].set_index("date")["close"]
    panel = merge_external(panel, implied_vol_features(vix, "vix"), strict=cfg.external_lag > 0)
    ivix = src.ibov_vix(cfg)
    if ivix is not None:
        panel = merge_external(panel, implied_vol_features(ivix, "ibov_vix"), strict=False)
    report["has_ibov_vix"] = ivix is not None

    panel["dow"] = panel["date"].dt.dayofweek
    panel = panel.sort_values(["asset_id", "date"]).reset_index(drop=True)
    return panel, report


def save(panel: pd.DataFrame, report: dict) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(DATA_PROCESSED / "vol_dataset.parquet", index=False)
    panel.to_csv(DATA_PROCESSED / "vol_dataset.csv.gz", index=False, compression="gzip")
    with open(DATA_PROCESSED / "build_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
