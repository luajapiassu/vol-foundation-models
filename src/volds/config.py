"""Configuração central do dataset.

Edite este arquivo para trocar ativos, datas ou fundos. Todo o resto do
pipeline lê daqui, então o notebook e o script `build_dataset.py` sempre
produzem o mesmo resultado para a mesma configuração.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

# Fator de anualização: ~252 pregões por ano.
TRADING_DAYS = 252


@dataclass
class Config:
    start: str = "2005-01-01"
    end: str | None = None  # None = até hoje

    # Índices com RV pronta na Oxford-Man Realized Library.
    # chave = ticker do Yahoo, valor = símbolo na Oxford-Man.
    indices: dict[str, str] = field(default_factory=lambda: {
        "^BVSP": ".BVSP",   # Ibovespa
        "^GSPC": ".SPX",    # S&P 500 (ajuda a validar a calibração e casa com o VIX)
    })

    # Ações líquidas da B3 (sem RV pronta: usamos estimadores OHLC).
    stocks: list[str] = field(default_factory=lambda: [
        "PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "BBAS3.SA",
        "ABEV3.SA", "WEGE3.SA", "B3SA3.SA",
    ])

    # Opcionais: ETFs e FIIs (ligue com include_optional=True).
    etfs: list[str] = field(default_factory=lambda: ["BOVA11.SA", "IVVB11.SA"])
    fiis: list[str] = field(default_factory=lambda: ["HGLG11.SA", "KNRI11.SA", "MXRF11.SA"])
    include_optional: bool = False

    # Fundos (cotas diárias da CVM). Se a lista estiver vazia, o pipeline
    # escolhe automaticamente os `n_funds` maiores fundos por patrimônio
    # que tenham histórico completo desde `funds_start`.
    fund_cnpjs: list[str] = field(default_factory=list)
    n_funds: int = 20
    funds_start: str = "2018-01-01"
    min_fund_cotistas: int = 100  # evita fundos exclusivos/de um cotista só
    # Fundos DI/renda fixa curta têm vol quase zero e não interessam para
    # previsão de volatilidade: descartamos quem tem vol anual abaixo disto.
    min_fund_vol_ann: float = 0.03

    # Séries do SGS/BCB (código -> nome da coluna).
    sgs_series: dict[int, str] = field(default_factory=lambda: {
        11: "selic_diaria",   # taxa Selic diária (% a.d.)
        432: "selic_meta",    # meta Selic definida pelo Copom (% a.a.)
        1: "usdbrl_ptax",     # dólar PTAX venda
    })

    # Arquivo CSV da Oxford-Man (o site saiu do ar em 2022; veja o README
    # para onde baixar uma cópia). Coloque em data/raw/.
    oxford_man_csv: Path = DATA_RAW / "oxfordmanrealizedvolatilityindices.csv"
    # Medida de RV da Oxford-Man usada como alvo (rv5 = RV com retornos de 5 min).
    oxford_man_measure: str = "rv5"

    # Arquivo opcional com o S&P/B3 Ibovespa VIX (colunas: date, close).
    ibov_vix_csv: Path = DATA_RAW / "sp_b3_ibovespa_vix.csv"

    # Defasagem (em pregões) aplicada a séries externas cujo fechamento pode
    # acontecer depois do fechamento da B3 no mesmo dia (ex.: VIX).
    external_lag: int = 1

    # Horizontes das labels (em pregões à frente).
    horizons: dict[str, int] = field(default_factory=lambda: {"d1": 1, "w5": 5, "m22": 22})

    # Janela da vol rolling dos fundos.
    fund_vol_window: int = 21


CFG = Config()
