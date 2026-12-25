"""Suite de pruebas unitarias e integracion para monitor-drift-modelos-mlops."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import numpy as np
import pytest

from main import run_cli
from src.drift_metrics import (
    calculate_categorical_psi,
    calculate_chi2_test,
    calculate_js_divergence,
    calculate_ks,
    calculate_psi,
    classify_drift_status,
)
from src.html_report import write_html_report
from src.model_monitor import run_monitoring_pipeline


@pytest.fixture(scope="module")
def pipeline_output() -> dict:
    """Ejecuta el pipeline determinista una sola vez por sesion de pruebas."""
    return run_monitoring_pipeline(seed=42)


def test_psi_near_zero_for_identical_arrays() -> None:
    """Arreglos identicos deben producir PSI cercano a cero y estado OK."""
    rng = np.random.default_rng(101)
    sample = rng.normal(loc=50.0, scale=10.0, size=2000)
    psi_val = calculate_psi(sample, sample.copy(), bins=10)
    assert 0.0 <= psi_val < 1e-9
    assert classify_drift_status(psi_val) == "OK"


def test_psi_and_ks_detect_shifted_distributions() -> None:
    """Un desplazamiento severo de media debe activar PSI >= 0.25 y KS p < 0.001."""
    rng = np.random.default_rng(202)
    ref = rng.normal(loc=0.35, scale=0.12, size=1800)
    shifted = rng.normal(loc=0.56, scale=0.14, size=1800)

    psi_val = calculate_psi(ref, shifted, bins=10)
    ks_res = calculate_ks(ref, shifted, alpha=0.001)

    assert psi_val >= 0.25
    assert classify_drift_status(psi_val) == "CRITICAL"
    assert float(ks_res["statistic"]) > 0.30
    assert float(ks_res["p_value"]) < 0.001
    assert ks_res["drift_detected"] is True


def test_js_divergence_symmetry_and_bounds() -> None:
    """La divergencia de Jensen-Shannon debe ser simetrica y acotada en [0.0, 1.0]."""
    rng = np.random.default_rng(303)
    arr_a = rng.normal(loc=10.0, scale=2.0, size=1500)
    arr_b = rng.normal(loc=12.5, scale=2.5, size=1500)
    disjoint_left = rng.uniform(0.0, 1.0, size=800)
    disjoint_right = rng.uniform(10.0, 11.0, size=800)

    js_same = calculate_js_divergence(arr_a, arr_a, bins=20)
    js_ab = calculate_js_divergence(arr_a, arr_b, bins=20)
    js_ba = calculate_js_divergence(arr_b, arr_a, bins=20)
    js_disjoint = calculate_js_divergence(disjoint_left, disjoint_right, bins=20)

    assert js_same == pytest.approx(0.0, abs=1e-12)
    assert js_ab == pytest.approx(js_ba, abs=1e-12)
    assert 0.0 < js_ab < 1.0
    assert 0.0 <= js_disjoint <= 1.0
    assert js_disjoint == pytest.approx(1.0, abs=1e-9)


def test_categorical_drift_psi_and_chi2() -> None:
    """Verifica deteccion de drift en columnas categoricas mediante PSI y Chi-cuadrado."""
    rng = np.random.default_rng(404)
    levels = ["App_Movil", "Sucursal_Digital", "Corresponsal_Aliado", "Agregador_Externo"]
    ref_cat = rng.choice(levels, size=2000, p=[0.46, 0.29, 0.16, 0.09])
    stable_cat = rng.choice(levels, size=2000, p=[0.455, 0.295, 0.16, 0.09])
    drifted_cat = rng.choice(levels, size=2000, p=[0.20, 0.15, 0.17, 0.48])

    psi_stable = calculate_categorical_psi(ref_cat, stable_cat)
    chi2_stable = calculate_chi2_test(ref_cat, stable_cat, alpha=0.001)

    psi_drift = calculate_categorical_psi(ref_cat, drifted_cat)
    chi2_drift = calculate_chi2_test(ref_cat, drifted_cat, alpha=0.001)

    assert psi_stable < 0.05
    assert chi2_stable["drift_detected"] is False
    assert psi_drift >= 0.25
    assert float(chi2_drift["p_value"]) < 0.001
    assert chi2_drift["drift_detected"] is True


def test_traffic_light_thresholds_and_validation() -> None:
    """Valida fronteras semaforicas SR 11-7 y manejo de entradas invalidas."""
    assert classify_drift_status(0.0) == "OK"
    assert classify_drift_status(0.0999) == "OK"
    assert classify_drift_status(0.10) == "WATCH"
    assert classify_drift_status(0.2499) == "WATCH"
    assert classify_drift_status(0.25) == "CRITICAL"

    with pytest.raises(ValueError):
        classify_drift_status(-0.01)
    with pytest.raises(ValueError):
        calculate_psi([], [1.0, 2.0])


def test_monthly_pipeline_detects_ok_watch_and_critical_cohorts(pipeline_output: dict) -> None:
    """El pipeline mensual debe clasificar M1/M2 como OK, M3 como WATCH y M4/M5 como CRITICAL."""
    summary = pipeline_output["summary"]
    monthly = summary["monthly_monitoring"]

    assert summary["total_records"] == 12000
    assert monthly["M1"]["overall_status"] == "OK"
    assert monthly["M2"]["overall_status"] == "OK"
    assert monthly["M1"]["governing_psi"] < 0.10
    assert monthly["M2"]["governing_psi"] < 0.10

    assert monthly["M3"]["overall_status"] == "WATCH"
    assert 0.10 <= monthly["M3"]["governing_psi"] < 0.25

    assert monthly["M4"]["overall_status"] == "CRITICAL"
    assert monthly["M5"]["overall_status"] == "CRITICAL"
    assert monthly["M5"]["governing_psi"] >= 0.25
    assert monthly["M5"]["governance_action"] == "CRITICAL / RETRAIN_REQUIRED"

    top_feat = monthly["M5"]["feature_drift"]["top_drifted_feature"]
    top_meta = monthly["M5"]["feature_drift"]["features"][top_feat]
    assert float(top_meta["psi"]) >= 0.25


def test_challenger_outperforms_degraded_champion_on_m5_eval(pipeline_output: dict) -> None:
    """El Challenger reentrenado en M4+M5_retrain debe superar al Champion degradado en M5_eval."""
    retrain = pipeline_output["summary"]["retraining"]
    champ = retrain["champion_on_m5_eval"]
    chall = retrain["challenger_on_m5_eval"]

    assert chall["roc_auc"] > champ["roc_auc"] + 0.05
    assert chall["brier_score"] < champ["brier_score"]
    assert retrain["delta_roc_auc"] > 0.05
    assert retrain["delta_brier_score"] < 0.0
    assert retrain["promote_challenger"] is True


def test_cli_end_to_end_outputs_and_fail_on_critical_exit_code(tmp_path: Path) -> None:
    """Verifica generacion de JSON, HTML, 3 PNGs y codigos de salida 0 vs 2 en CLI."""
    rc_default = run_cli(["--output-dir", str(tmp_path)])
    assert rc_default == 0

    json_file = tmp_path / "reports" / "resumen_drift.json"
    html_file = tmp_path / "reports" / "reporte_drift_mlops.html"
    img_1 = tmp_path / "docs" / "img" / "01_evolucion_psi_por_variable.png"
    img_2 = tmp_path / "docs" / "img" / "02_distribucion_baseline_vs_drift.png"
    img_3 = tmp_path / "docs" / "img" / "03_degradacion_y_reentrenamiento_auc.png"

    for artifact in (json_file, html_file, img_1, img_2, img_3):
        assert artifact.exists()
        assert artifact.stat().st_size > 1024

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["alerts"]["has_critical_drift"] is True

    rc_strict = run_cli(["--output-dir", str(tmp_path), "--fail-on-critical"])
    assert rc_strict == 2


def test_html_report_escapes_untrusted_strings(pipeline_output: dict, tmp_path: Path) -> None:
    """Garantiza que html.escape neutralice etiquetas HTML en valores dinamicos."""
    tampered = copy.deepcopy(pipeline_output["summary"])
    tampered["entity"] = "<script>alert('xss')</script>"
    out_html = write_html_report(tampered, tmp_path / "escaped.html")
    rendered = out_html.read_text(encoding="utf-8")

    assert "<script>alert" not in rendered
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in rendered


def test_source_files_have_zero_assert_statements() -> None:
    """Garantiza cero sentencias assert en src/ y main.py para cumplimiento Bandit B101."""
    repo_root = Path(__file__).resolve().parent.parent
    targets = [repo_root / "main.py"] + sorted((repo_root / "src").glob("*.py"))
    for py_file in targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(assert_nodes) == 0, f"Se encontro assert en {py_file}"
