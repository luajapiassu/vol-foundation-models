"""Feature engineering e labels.

Regra de ouro (sem vazamento): a linha da data t só pode usar informação
disponível até o fechamento de t. As labels, ao contrário, olham para o
futuro (t+1 em diante) e são exatamente o que o modelo vai tentar prever.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimators as est
from .config import TRADING_DAYS

# Piso para o log: evita log(0) em dias sem variação (ex.: cota parada).
# 1e-8 de variância diária equivale a ~0,16% de vol anual.
LOG_FLOOR = 1e-8


def safe_log(x: pd.Series) -> pd.Series:
    return np.log(x.clip(lower=LOG_FLOOR))


# ---------------------------------------------------------------------------
# Blocos de features
# ---------------------------------------------------------------------------
def return_features(close: pd.Series, open_: pd.Series | None = None) -> pd.DataFrame:
    """Retornos em log e transformações usadas em modelos de vol."""
    r = np.log(close).diff()
    out = pd.DataFrame({
        "ret": r,
        "ret_sq": r ** 2,
        "ret_abs": r.abs(),
        # Efeito alavancagem: quedas aumentam mais a vol do que altas.
        "ret_neg": r.clip(upper=0.0),
        "ret_5d": np.log(close).diff(5),
        "ret_22d": np.log(close).diff(22),
    })
    if open_ is not None:
        out["ret_overnight"] = np.log(open_ / close.shift(1))  # fechamento -> abertura
        out["ret_intraday"] = np.log(close / open_)            # abertura -> fechamento
    return out


def ohlc_features(df: pd.DataFrame) -> pd.DataFrame:
    """Estimadores de variância diária a partir de OHLC."""
    return pd.DataFrame({
        "var_parkinson": est.parkinson(df),
        "var_gk": est.garman_klass(df),
        "var_rs": est.rogers_satchell(df),
    }, index=df.index)


def har_features(var: pd.Series, prefix: str) -> pd.DataFrame:
    """Componentes do modelo HAR (Corsi, 2009).

    A ideia: a vol de amanhã depende da vol de ontem (d), da média da última
    semana (w, 5 pregões) e do último mês (m, 22 pregões). Cada componente
    usa só dados até t (rolling para trás), então não há vazamento.
    """
    d = var
    w = var.rolling(5, min_periods=4).mean()
    m = var.rolling(22, min_periods=18).mean()
    return pd.DataFrame({
        f"{prefix}_d": d, f"{prefix}_w": w, f"{prefix}_m": m,
        f"log_{prefix}_d": safe_log(d), f"log_{prefix}_w": safe_log(w), f"log_{prefix}_m": safe_log(m),
    })


def rolling_vol(r: pd.Series, windows=(5, 21, 63)) -> pd.DataFrame:
    """Desvio-padrão rolling dos retornos, anualizado."""
    return pd.DataFrame({
        f"vol_roll_{w}d": r.rolling(w, min_periods=int(w * 0.8)).std() * np.sqrt(TRADING_DAYS)
        for w in windows
    })


# ---------------------------------------------------------------------------
# Labels (o futuro)
# ---------------------------------------------------------------------------
def future_mean(s: pd.Series, h: int) -> pd.Series:
    """Média de s em t+1, ..., t+h, alinhada na data t.

    s.rolling(h).mean() na data t+h é a média de t+1..t+h; o shift(-h)
    traz esse valor de volta para a linha t. Nas últimas h linhas não há
    futuro suficiente e a label fica NaN (não completamos com nada).
    """
    return s.rolling(h, min_periods=h).mean().shift(-h)


def make_labels(var: pd.Series, horizons: dict[str, int]) -> pd.DataFrame:
    out = {}
    for name, h in horizons.items():
        y = future_mean(var, h)
        out[f"y_var_{name}"] = y
        out[f"y_logvar_{name}"] = safe_log(y)
        out[f"y_vol_ann_{name}"] = np.sqrt(TRADING_DAYS * y)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Calibração RV x proxy OHLC
# ---------------------------------------------------------------------------
def fit_calibration(rv: pd.Series, proxy: pd.Series, train_end: str | None = None) -> dict:
    """Ajusta log(RV) = a + b*log(proxy) por mínimos quadrados.

    Trabalhar em log deixa a relação quase linear e reduz o peso de dias
    extremos. Para voltar à escala de variância usamos a correção
    exp(a + b*x + s2/2), em que s2 é a variância do resíduo (correção de
    viés da log-normal); sem ela a média do proxy calibrado sai baixa.
    """
    df = pd.DataFrame({"rv": rv, "px": proxy}).dropna()
    df = df[(df["rv"] > 0) & (df["px"] > 0)]
    if train_end is not None:
        df = df[df.index <= pd.Timestamp(train_end)]
    x, y = np.log(df["px"].values), np.log(df["rv"].values)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    return {"a": float(a), "b": float(b), "s2": float(resid.var()), "n": int(len(df)),
            "start": str(df.index.min())[:10], "end": str(df.index.max())[:10]}


def apply_calibration(proxy: pd.Series, params: dict) -> pd.Series:
    lp = safe_log(proxy)
    out = np.exp(params["a"] + params["b"] * lp + params["s2"] / 2.0)
    return out.where(proxy.notna() & (proxy > 0))


def calibration_metrics(rv: pd.Series, proxy_cal: pd.Series, proxy_raw: pd.Series | None = None) -> dict:
    df = pd.DataFrame({"rv": rv, "cal": proxy_cal}).dropna()
    df = df[(df["rv"] > 0) & (df["cal"] > 0)]
    lr, lc = np.log(df["rv"]), np.log(df["cal"])
    m = {
        "n": int(len(df)),
        "corr_log": float(np.corrcoef(lr, lc)[0, 1]),
        "r2_log": float(1 - ((lr - lc) ** 2).sum() / ((lr - lr.mean()) ** 2).sum()),
        "mean_ratio_cal_over_rv": float(df["cal"].mean() / df["rv"].mean()),
        "corr_log_vol_22d": float(np.corrcoef(
            np.log(df["rv"].rolling(22).mean().dropna()),
            np.log(df["cal"].rolling(22).mean().dropna()))[0, 1]),
    }
    if proxy_raw is not None:
        raw = proxy_raw.reindex(df.index)
        m["mean_ratio_raw_over_rv"] = float(raw.mean() / df["rv"].mean())
    return m
