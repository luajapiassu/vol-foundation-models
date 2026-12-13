"""Gera o dataset completo: python build_dataset.py [--refresh] [--no-funds]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from volds.build import build_dataset, save  # noqa: E402
from volds.config import CFG  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="baixa tudo de novo, ignorando o cache")
    ap.add_argument("--no-funds", action="store_true", help="pula os fundos da CVM (download grande)")
    args = ap.parse_args()
    panel, report = build_dataset(CFG, refresh=args.refresh, with_funds=not args.no_funds)
    save(panel, report)
    print(panel.groupby(["asset_type", "target_source"]).size())
    print(f"{len(panel):,} linhas, {panel['asset_id'].nunique()} ativos -> data/processed/")
