"""Punto de entrada CLI para el pipeline de monitoreo de drift MLOps (SR 11-7)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.charts import generate_all_charts
from src.html_report import write_html_report, write_json_summary
from src.model_monitor import run_monitoring_pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de linea de comandos."""
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps de monitoreo de Data/Concept Drift para riesgo de credito."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directorio raiz donde se escriben reports/ y docs/img/.",
    )
    parser.add_argument(
        "--fail-on-critical",
        action="store_true",
        help="Retorna codigo de salida 2 si se detecta drift CRITICAL en alguna cohorte.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla determinista para simulacion y entrenamiento (default: 42).",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Ejecuta el pipeline completo y retorna el codigo de salida del proceso."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_dir = Path(args.output_dir).resolve()
    reports_dir = base_dir / "reports"
    img_dir = base_dir / "docs" / "img"

    result = run_monitoring_pipeline(seed=int(args.seed))
    summary = result["summary"]
    artifacts = result["artifacts"]

    json_path = write_json_summary(summary, reports_dir / "resumen_drift.json")
    html_path = write_html_report(summary, reports_dir / "reporte_drift_mlops.html")
    chart_paths = generate_all_charts(summary, artifacts, img_dir)

    base_auc = summary["baseline"]["performance"]["roc_auc"]
    m5_rep = summary["monthly_monitoring"]["M5"]
    retrain = summary["retraining"]

    print(f"[OK] Entidad: {summary['entity']} | Registros: {summary['total_records']:,}")
    print(f"[OK] Baseline M0_ref ROC-AUC: {base_auc:.4f}")
    for name in ["M1", "M2", "M3", "M4", "M5"]:
        rep = summary["monthly_monitoring"][name]
        print(
            f"  - {name} ({rep['period']}): status={rep['overall_status']:<8} "
            f"max_feat_psi={rep['feature_drift']['max_feature_psi']:.4f} "
            f"score_psi={rep['score_drift']['psi']:.4f} "
            f"ROC-AUC={rep['performance']['roc_auc']:.4f} "
            f"Brier={rep['performance']['brier_score']:.4f}"
        )
    print(
        f"[OK] Reentrenamiento M5_eval -> Champion AUC={retrain['champion_on_m5_eval']['roc_auc']:.4f} "
        f"(Brier={retrain['champion_on_m5_eval']['brier_score']:.4f}) vs "
        f"Challenger AUC={retrain['challenger_on_m5_eval']['roc_auc']:.4f} "
        f"(Brier={retrain['challenger_on_m5_eval']['brier_score']:.4f})"
    )
    print(f"[OK] Resumen JSON: {json_path}")
    print(f"[OK] Reporte HTML: {html_path}")
    print(f"[OK] Graficos generados: {len(chart_paths)} en {img_dir}")

    if args.fail_on_critical and summary["alerts"]["has_critical_drift"]:
        print(
            f"[ALERTA SR 11-7] Drift CRITICAL detectado en {summary['alerts']['critical_cohorts']} "
            f"(PSI M5 = {m5_rep['governing_psi']:.4f}). Retornando exit code 2."
        )
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
