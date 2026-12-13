"""Download e leitura das fontes de dados brutos.

Cada função grava um cache em data/raw/ e, se o cache já existir, lê dele
(passe refresh=True para baixar de novo). Assim o notebook roda rápido na
segunda vez e o resultado fica reprodutível.
"""
from __future__ import annotations

import io
import time
import zipfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import DATA_RAW, Config

HEADERS = {"User-Agent": "Mozilla/5.0 (vol-foundation-models research script)"}


def _cache(name: str) -> Path:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    return DATA_RAW / name


def _get(url: str, retries: int = 3, timeout: int = 60) -> requests.Response:
    """GET com retentativas e espera crescente (2 s, 4 s, 6 s...)."""
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.HTTPError as e:  # 404 não adianta repetir
            if e.response is not None and e.response.status_code == 404:
                raise
            last = e
        except requests.RequestException as e:
            last = e
        time.sleep(2 * (i + 1))
    raise last  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Yahoo Finance (OHLC diário, VIX, intradiário recente)
# ---------------------------------------------------------------------------
def yahoo_ohlc(tickers: list[str], start: str, end: str | None = None,
               refresh: bool = False) -> pd.DataFrame:
    """OHLC diário em formato longo: date, ticker, open, high, low, close, volume.

    Usa auto_adjust=True: preços ajustados por proventos e desdobramentos,
    para que os retornos não tenham saltos falsos em dia de dividendo.
    """
    import yfinance as yf

    frames = []
    for t in tickers:
        path = _cache(f"yahoo_{t.replace('^', 'IDX_').replace('=', '_')}.parquet")
        if path.exists() and not refresh:
            frames.append(pd.read_parquet(path))
            continue
        raw = yf.download(t, start=start, end=end, auto_adjust=True,
                          progress=False, threads=False)
        if raw.empty:
            print(f"[aviso] Yahoo não retornou dados para {t}")
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df.rename_axis("date").reset_index()
        df.insert(1, "ticker", t)
        df.to_parquet(path, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def yahoo_intraday(ticker: str, interval: str = "5m", period: str = "60d") -> pd.Series:
    """Fechamentos intradiários recentes (o Yahoo só guarda ~60 dias de 5 min
    e ~730 dias de 1 h). Serve para checar o proxy OHLC depois de 2022."""
    import yfinance as yf

    raw = yf.download(ticker, interval=interval, period=period,
                      auto_adjust=True, progress=False, threads=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    s = raw["Close"].dropna()
    if s.index.tz is not None:
        tz = "America/Sao_Paulo" if ticker.endswith(".SA") or ticker == "^BVSP" else "America/New_York"
        s.index = s.index.tz_convert(tz).tz_localize(None)
    return s


# ---------------------------------------------------------------------------
# Oxford-Man Realized Library (RV pronta; a cópia usada vai de 2000 a abril de 2021)
# ---------------------------------------------------------------------------
def oxford_man(cfg: Config) -> pd.DataFrame:
    """Lê o CSV da Oxford-Man e devolve date, om_symbol e as medidas de RV.

    O arquivo original tem uma linha por (dia, índice), com a data como
    texto com fuso (ex.: '2000-01-03 00:00:00+01:00'). Usamos só a parte
    da data, que já é a data local do pregão.
    """
    path = Path(cfg.oxford_man_csv)
    if not path.exists():
        raise FileNotFoundError(
            f"Não achei {path}. A Oxford-Man saiu do ar em 2022; baixe uma "
            "cópia do arquivo 'oxfordmanrealizedvolatilityindices.csv' (veja o "
            "README) e coloque em data/raw/."
        )
    om = pd.read_csv(path)
    first = om.columns[0]
    om = om.rename(columns={first: "datetime", "Symbol": "om_symbol"})
    om["date"] = pd.to_datetime(om["datetime"].astype(str).str[:10])
    keep = ["date", "om_symbol", "rv5", "rv5_ss", "rv10", "bv", "medrv",
            "rk_parzen", "open_to_close", "nobs", "close_price"]
    keep = [c for c in keep if c in om.columns]
    om = om[keep]
    return om[om["om_symbol"].isin(cfg.indices.values())].reset_index(drop=True)


# ---------------------------------------------------------------------------
# BCB / SGS (Selic, câmbio)
# ---------------------------------------------------------------------------
def sgs(code: int, start: str, end: str | None = None, refresh: bool = False) -> pd.Series:
    """Baixa uma série do SGS. A API limita cada consulta a 10 anos, então
    quebramos o período em blocos."""
    path = _cache(f"sgs_{code}.parquet")
    if path.exists() and not refresh:
        return pd.read_parquet(path)["value"]
    d0 = pd.Timestamp(start)
    d1 = pd.Timestamp(end) if end else pd.Timestamp(date.today())
    parts = []
    while d0 <= d1:
        de = min(d0 + pd.DateOffset(years=10) - pd.Timedelta(days=1), d1)
        url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json"
               f"&dataInicial={d0:%d/%m/%Y}&dataFinal={de:%d/%m/%Y}")
        # A API do BCB oscila bastante (erros 502/503 frequentes): insistimos mais.
        js = _get(url, retries=10).json()
        if js:
            parts.append(pd.DataFrame(js))
        d0 = de + pd.Timedelta(days=1)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["value"] = pd.to_numeric(df["valor"], errors="coerce")
    s = df.drop_duplicates("date").set_index("date")["value"].sort_index()
    s.to_frame().to_parquet(path)
    return s


def macro_sgs(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    cols = {name: sgs(code, cfg.start, cfg.end, refresh) for code, name in cfg.sgs_series.items()}
    return pd.DataFrame(cols).sort_index()


# ---------------------------------------------------------------------------
# S&P/B3 Ibovespa VIX (opcional)
# ---------------------------------------------------------------------------
def ibov_vix(cfg: Config) -> pd.Series | None:
    """O S&P/B3 Ibovespa VIX não tem API aberta estável. Se você baixar o
    histórico (site da S&P DJI ou da B3) e salvar como CSV com colunas
    `date, close` em data/raw/, ele entra como feature. Sem o arquivo,
    devolve None e o pipeline segue sem ele."""
    path = Path(cfg.ibov_vix_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], dayfirst=False)
    return df.set_index("date")["close"].sort_index().rename("ibov_vix")


# ---------------------------------------------------------------------------
# CVM: informe diário de fundos (cotas)
# ---------------------------------------------------------------------------
CVM_BASE = "https://dados.cvm.gov.br/dados/FI/DOC/INF_DIARIO/DADOS"


def _cvm_month_zip(year: int, month: int, refresh: bool = False) -> bytes | None:
    path = _cache(f"cvm_inf_diario_{year}{month:02d}.zip")
    if path.exists() and not refresh:
        return path.read_bytes()
    try:
        content = _get(f"{CVM_BASE}/inf_diario_fi_{year}{month:02d}.zip", timeout=180).content
    except requests.HTTPError:
        return None
    path.write_bytes(content)
    return content


def _cvm_year_hist_zip(year: int, refresh: bool = False) -> bytes | None:
    path = _cache(f"cvm_inf_diario_hist_{year}.zip")
    if path.exists() and not refresh:
        return path.read_bytes()
    try:
        content = _get(f"{CVM_BASE}/HIST/inf_diario_fi_{year}.zip", timeout=300).content
    except requests.HTTPError:
        return None
    path.write_bytes(content)
    return content


def _read_cvm_zip(content: bytes, cnpjs: set[str] | None) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for name in z.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with z.open(name) as f:
                df = pd.read_csv(f, sep=";", encoding="latin-1", dtype=str)
            # Depois da Resolução CVM 175 (out/2023) as colunas mudaram de nome.
            df = df.rename(columns={
                "CNPJ_FUNDO_CLASSE": "CNPJ_FUNDO",
                "TP_FUNDO_CLASSE": "TP_FUNDO",
            })
            if "ID_SUBCLASSE" in df.columns:
                # Fica só com a classe (linhas sem subclasse) para não duplicar cotas.
                sub = df["ID_SUBCLASSE"].fillna("")
                df = df[sub == ""]
            if cnpjs is not None:
                df = df[df["CNPJ_FUNDO"].isin(cnpjs)]
            frames.append(df[["CNPJ_FUNDO", "DT_COMPTC", "VL_QUOTA",
                              "VL_PATRIM_LIQ", "NR_COTST"]])
    if not frames:
        return pd.DataFrame(columns=["CNPJ_FUNDO", "DT_COMPTC", "VL_QUOTA",
                                     "VL_PATRIM_LIQ", "NR_COTST"])
    return pd.concat(frames, ignore_index=True)


def _months(start: str, end: str | None):
    p0 = pd.Period(pd.Timestamp(start), "M")
    p1 = pd.Period(pd.Timestamp(end) if end else pd.Timestamp(date.today()), "M")
    p = p0
    while p <= p1:
        yield p.year, p.month
        p += 1


def cvm_fund_quotas(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """Cotas diárias dos fundos escolhidos: date, cnpj, quota, pl, cotistas.

    Se cfg.fund_cnpjs estiver vazio, escolhe os maiores fundos por patrimônio
    no último mês disponível (com pelo menos cfg.min_fund_cotistas cotistas)
    e depois mantém só os que têm histórico desde cfg.funds_start.
    """
    out_path = _cache("cvm_fund_quotas_selected.parquet")
    if out_path.exists() and not refresh and not cfg.fund_cnpjs:
        return pd.read_parquet(out_path)

    months = list(_months(cfg.funds_start, cfg.end))

    # 1) Universo de candidatos.
    if cfg.fund_cnpjs:
        cnpjs = set(cfg.fund_cnpjs)
    else:
        latest = None
        for y, m in reversed(months):
            content = _cvm_month_zip(y, m, refresh)
            if content:
                latest = _read_cvm_zip(content, None)
                break
        if latest is None:
            raise RuntimeError("Não consegui baixar nenhum mês do informe diário da CVM.")
        latest["VL_PATRIM_LIQ"] = pd.to_numeric(latest["VL_PATRIM_LIQ"], errors="coerce")
        latest["NR_COTST"] = pd.to_numeric(latest["NR_COTST"], errors="coerce")
        last_day = latest.sort_values("DT_COMPTC").groupby("CNPJ_FUNDO").tail(1)
        last_day = last_day[last_day["NR_COTST"] >= cfg.min_fund_cotistas]
        cnpjs = set(last_day.nlargest(cfg.n_funds * 20, "VL_PATRIM_LIQ")["CNPJ_FUNDO"])

    # 2) Histórico dos candidatos, mês a mês (ou ano a ano no HIST).
    frames = []
    hist_years_done: set[int] = set()
    for y, m in months:
        content = _cvm_month_zip(y, m, refresh)
        if content is None and y not in hist_years_done:
            hist = _cvm_year_hist_zip(y, refresh)
            hist_years_done.add(y)
            if hist is not None:
                frames.append(_read_cvm_zip(hist, cnpjs))
            continue
        if content is not None:
            frames.append(_read_cvm_zip(content, cnpjs))
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"CNPJ_FUNDO": "cnpj", "DT_COMPTC": "date", "VL_QUOTA": "quota",
                            "VL_PATRIM_LIQ": "pl", "NR_COTST": "cotistas"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ["quota", "pl", "cotistas"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(["cnpj", "date"], keep="last").sort_values(["cnpj", "date"])
    df = df[df["date"] >= pd.Timestamp(cfg.funds_start)]

    # 3) Fica com quem tem histórico completo e escolhe os maiores.
    if not cfg.fund_cnpjs:
        first = df.groupby("cnpj")["date"].min()
        ok = first[first <= pd.Timestamp(cfg.funds_start) + pd.Timedelta(days=10)].index
        r = np.log(df["quota"]).groupby(df["cnpj"]).diff()
        vol = r[r.abs() < 0.25].groupby(df["cnpj"]).std() * np.sqrt(252)
        ok = ok.intersection(vol[vol >= cfg.min_fund_vol_ann].index)
        last_pl = df[df["cnpj"].isin(ok)].groupby("cnpj")["pl"].last()
        chosen = last_pl.nlargest(cfg.n_funds).index
        df = df[df["cnpj"].isin(chosen)]
        df.to_parquet(out_path, index=False)
    return df.reset_index(drop=True)


def cvm_fund_names(refresh: bool = False) -> pd.DataFrame:
    """Nome e classe dos fundos (cadastro da CVM). Melhor esforço: se falhar,
    devolve vazio e o dataset fica só com o CNPJ."""
    path = _cache("cvm_cad_fi.parquet")
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    try:
        r = _get("https://dados.cvm.gov.br/dados/FI/CAD/DADOS/cad_fi.csv", timeout=180)
        cad = pd.read_csv(io.BytesIO(r.content), sep=";", encoding="latin-1", dtype=str)
        cad = cad.rename(columns={"CNPJ_FUNDO": "cnpj", "DENOM_SOCIAL": "fund_name",
                                  "CLASSE": "fund_class"})
        cad = cad[["cnpj", "fund_name", "fund_class"]].drop_duplicates("cnpj", keep="last")
        cad.to_parquet(path, index=False)
        return cad
    except Exception as e:  # noqa: BLE001
        print(f"[aviso] cadastro da CVM indisponível: {e}")
        return pd.DataFrame(columns=["cnpj", "fund_name", "fund_class"])
