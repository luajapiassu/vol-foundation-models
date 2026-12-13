"""Estimadores de variância diária a partir de preços OHLC.

Todos retornam a VARIÂNCIA de um dia (não o desvio-padrão), na mesma unidade
da RV da Oxford-Man (retornos em log, ao quadrado). Para virar volatilidade
anualizada: sqrt(252 * variância).

Referências:
- Parkinson (1980): usa só máxima e mínima.
- Garman & Klass (1980): máxima, mínima, abertura e fechamento.
- Rogers & Satchell (1991): robusto a tendência (drift) no preço.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Remove pregões com OHLC inconsistente.

    O Yahoo às vezes traz dias com máxima == mínima (sem dado intradiário)
    ou máxima abaixo do fechamento. Esses dias geram variância zero ou
    negativa e estragariam os estimadores, então viram NaN.
    """
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    bad = (
        (h <= l)
        | (h < np.maximum(o, c) * (1 - 1e-6))
        | (l > np.minimum(o, c) * (1 + 1e-6))
        | (o <= 0) | (c <= 0) | (l <= 0)
    )
    out.loc[bad, ["open", "high", "low"]] = np.nan
    return out


def parkinson(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    return (hl ** 2) / (4.0 * LN2)


def garman_klass(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl ** 2 - (2.0 * LN2 - 1.0) * co ** 2


def rogers_satchell(df: pd.DataFrame) -> pd.Series:
    h, l, o, c = df["high"], df["low"], df["open"], df["close"]
    return np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)


def close_to_close_sq(close: pd.Series) -> pd.Series:
    """Retorno log ao quadrado: o proxy mais simples (e mais ruidoso)."""
    return np.log(close).diff() ** 2


def rv_from_intraday(prices: pd.Series) -> pd.Series:
    """RV 'de verdade': soma dos retornos intradiários ao quadrado, por dia.

    `prices` deve ter índice datetime com barras intradiárias (ex.: 5 min).
    O retorno da primeira barra de cada dia (gap overnight) é descartado,
    igual à Oxford-Man, que mede só o período de pregão.
    """
    p = prices.dropna()
    day = p.index.normalize()
    r = np.log(p).groupby(day).diff()  # diff dentro do dia: descarta overnight
    return (r ** 2).groupby(day).sum(min_count=1).rename("rv_intraday")
