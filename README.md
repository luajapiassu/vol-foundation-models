# vol-foundation-models

Previsão de volatilidade com foundation models de séries temporais (Chronos, TimesFM, Moirai).
**Etapa 1 (este repositório por enquanto): dados e feature engineering.** O modelo vem depois.

## Como rodar

```bash
pip install -r requirements.txt
# 1) coloque o CSV da Oxford-Man em data/raw/ (veja abaixo)
# 2) gere o dataset
python build_dataset.py            # tudo (fundos da CVM incluídos, download grande)
python build_dataset.py --no-funds # rápido, sem fundos
# ou abra o notebook explicado:
jupyter notebook notebooks/01_dataset_volatilidade.ipynb
# testes (sem internet, inclui o teste de vazamento)
pytest -q
```

Saída em `data/processed/`: `vol_dataset.parquet`, `vol_dataset.csv.gz` e `build_report.json` (calibração e fundos escolhidos).

## Fontes

| Fonte | Uso |
|---|---|
| Yahoo Finance (`yfinance`) | OHLC diário: Ibovespa, S&P 500, ações da B3, VIX |
| Oxford-Man Realized Library | RV de 5 min pronta (`rv5`) de .BVSP e .SPX, 2000 até 13/04/2021 (cópia usada; veja abaixo) |
| BCB/SGS | Selic diária (11), meta Selic (432), dólar PTAX (1) |
| CVM, dados abertos | Cotas diárias de fundos (informe diário) |
| S&P/B3 Ibovespa VIX | Opcional: salve `data/raw/sp_b3_ibovespa_vix.csv` com colunas `date, close` |

**Oxford-Man:** o site oficial saiu do ar em 2022 e a cópia do Internet Archive não está acessível. Usamos a cópia de `oxfordmanrealizedvolatilityindices.csv` publicada em [morelhugo/Volatility-is-rough](https://github.com/morelhugo/Volatility-is-rough) (pasta `Data & Notebook`, zip), que vai de 03/01/2000 a 13/04/2021. Ela foi conferida contra uma segunda cópia independente ([LuukOudshoorn25/HighFrequencyTrading](https://github.com/LuukOudshoorn25/HighFrequencyTrading), até 21/01/2021): a `rv5` de .BVSP e .SPX é idêntica em todos os dias em comum. Descompacte e salve em `data/raw/`.

## Decisões importantes

- **Alvo dos índices:** RV Oxford-Man enquanto existe. Depois do fim da cópia da Oxford-Man (13/04/2021), **Garman-Klass calibrado** (`ln RV = a + b ln GK`, com correção de viés). Não há fonte intradiária gratuita com histórico desde então (Yahoo guarda ~60 dias de 5 min; o histórico intradiário da B3 é pago). A coluna `target_source` diz de onde veio cada valor, e `build_report.json` traz a qualidade da calibração dentro e fora da amostra.
- **Alvo das ações:** Garman-Klass cru (`target_source = gk`). A Oxford-Man não tem ações.
- **Alvo dos fundos:** retorno diário ao quadrado (`ret_sq_daily`). Fundos só têm cota de fechamento.
- **Sem vazamento:** features da linha *t* usam só dados até o fechamento de *t*. O VIX entra defasado em 1 pregão. Labels são médias de *t+1* a *t+h*. `tests/test_features.py` verifica isso.

## Colunas principais

| Grupo | Colunas |
|---|---|
| Identificação | `date`, `asset_id`, `asset_name`, `asset_type` (index/stock/fund/etf/fii) |
| Alvo do dia | `target_var` (variância diária), `log_target_var`, `target_vol_ann`, `target_source`, `rv_oxford_man`, `var_gk_cal` |
| HAR | `har_d`, `har_w`, `har_m` e `log_har_*` (médias de 1, 5 e 22 pregões do alvo) |
| Retornos | `ret`, `ret_sq`, `ret_abs`, `ret_neg`, `ret_5d`, `ret_22d`, `ret_overnight`, `ret_intraday` |
| Estimadores OHLC | `var_parkinson`, `var_gk`, `var_rs`, `var_cc`, `vol_roll_5d/21d/63d` |
| Vol implícita | `vix`, `log_vix`, `vix_chg_1d`, `vix_var_daily` (+ `ibov_vix_*` se houver) |
| Macro | `selic_meta`, `selic_meta_chg_63d`, `selic_aa`, `usdbrl_ret`, `usdbrl_vol_21d` |
| Fundos | `fund_pl`, `fund_cotistas` |
| Labels (futuro) | `y_var_{d1,w5,m22}`, `y_logvar_*`, `y_vol_ann_*` |

Variâncias são diárias. Vol anual = `sqrt(252 * variância)`.

## Estrutura

```
src/volds/config.py      # ativos, datas, fundos, horizontes
src/volds/sources.py     # downloads com cache em data/raw/
src/volds/estimators.py  # Parkinson, Garman-Klass, Rogers-Satchell, RV intradiária
src/volds/features.py    # HAR, retornos, labels, calibração
src/volds/build.py       # monta o painel final
notebooks/01_dataset_volatilidade.ipynb
tests/
```
