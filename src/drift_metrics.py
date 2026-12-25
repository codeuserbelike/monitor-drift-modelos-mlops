"""Metricas estadisticas de Data Drift para monitoreo MLOps (SR 11-7).

Implementa:
- Population Stability Index (PSI) numerico con bordes por cuantiles de referencia y suavizado de Laplace.
- Prueba de Kolmogorov-Smirnov de dos muestras (KS).
- Divergencia de Jensen-Shannon (JS) acotada en [0.0, 1.0] con logaritmo base 2 y soporte simetrico.
- PSI categorico y prueba Chi-cuadrado de contingencia para variables categoricas.
- Clasificacion semaforica regulatoria (OK, WATCH, CRITICAL).
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats

PSI_WATCH_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
LAPLACE_EPS = 1e-6


def _to_clean_float_array(values: Any, name: str) -> np.ndarray:
    """Convierte una secuencia numerica a arreglo 1D finito sin valores faltantes."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(f"El arreglo '{name}' no contiene valores numericos finitos.")
    return arr


def _to_clean_str_array(values: Any, name: str) -> np.ndarray:
    """Convierte una secuencia categorica a arreglo 1D de cadenas limpias."""
    series = pd.Series(values).dropna().astype(str)
    if series.empty:
        raise ValueError(f"La serie categorica '{name}' no contiene valores validos.")
    return series.to_numpy()


def classify_drift_status(psi_value: float) -> str:
    """Clasifica el nivel de drift segun semaforo MRM estandar en banca."""
    if np.isnan(psi_value) or psi_value < 0.0:
        raise ValueError("El valor de PSI debe ser un numero no negativo.")
    if psi_value < PSI_WATCH_THRESHOLD:
        return "OK"
    if psi_value < PSI_CRITICAL_THRESHOLD:
        return "WATCH"
    return "CRITICAL"


def governance_action_for_status(status: str) -> str:
    """Traduce el estado semaforico a la accion operativa de gobierno SR 11-7."""
    mapping = {
        "OK": "OPERACION_ESTABLE",
        "WATCH": "VIGILANCIA_REFORZADA",
        "CRITICAL": "CRITICAL / RETRAIN_REQUIRED",
    }
    if status not in mapping:
        raise ValueError(f"Estado de drift no reconocido: {status}")
    return mapping[status]


def calculate_psi(
    reference: Any,
    current: Any,
    bins: int = 10,
    eps: float = LAPLACE_EPS,
) -> float:
    """Calcula Population Stability Index (PSI) usando cuantiles de referencia y suavizado de Laplace."""
    if bins < 2:
        raise ValueError("El numero de bins para PSI debe ser al menos 2.")
    if eps <= 0.0:
        raise ValueError("El parametro de suavizado eps debe ser positivo.")

    ref = _to_clean_float_array(reference, "reference")
    cur = _to_clean_float_array(current, "current")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.quantile(ref, quantiles)
    unique_edges = np.unique(raw_edges)

    if unique_edges.size < 2:
        center = float(unique_edges[0])
        edges = np.array([-np.inf, center - 1e-9, center + 1e-9, np.inf], dtype=float)
    else:
        edges = unique_edges.astype(float).copy()
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_prop = ref_counts.astype(float) / float(ref_counts.sum())
    cur_prop = cur_counts.astype(float) / float(cur_counts.sum())

    ref_smooth = (ref_prop + eps) / float(np.sum(ref_prop + eps))
    cur_smooth = (cur_prop + eps) / float(np.sum(cur_prop + eps))

    psi = float(np.sum((cur_smooth - ref_smooth) * np.log(cur_smooth / ref_smooth)))
    return max(0.0, psi)


def calculate_ks(
    reference: Any,
    current: Any,
    alpha: float = 0.001,
) -> dict[str, float | bool]:
    """Ejecuta la prueba Kolmogorov-Smirnov de dos muestras entre referencia y produccion."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("El nivel de significancia alpha debe estar en (0, 1).")

    ref = _to_clean_float_array(reference, "reference")
    cur = _to_clean_float_array(current, "current")

    res = stats.ks_2samp(ref, cur, alternative="two-sided", method="auto")
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    return {
        "statistic": stat_val,
        "p_value": p_val,
        "drift_detected": bool(p_val < alpha),
    }


def calculate_js_divergence(
    reference: Any,
    current: Any,
    bins: int = 20,
) -> float:
    """Calcula la divergencia de Jensen-Shannon simetrica y acotada en [0.0, 1.0] (log base 2)."""
    if bins < 2:
        raise ValueError("El numero de bins para divergencia JS debe ser al menos 2.")

    ref = _to_clean_float_array(reference, "reference")
    cur = _to_clean_float_array(current, "current")

    low = min(float(np.min(ref)), float(np.min(cur)))
    high = max(float(np.max(ref)), float(np.max(cur)))
    if low == high:
        return 0.0

    edges = np.linspace(low, high, bins + 1)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    p = ref_counts.astype(float) / float(ref_counts.sum())
    q = cur_counts.astype(float) / float(cur_counts.sum())
    m = 0.5 * (p + q)

    p_mask = p > 0.0
    q_mask = q > 0.0

    kl_pm = float(np.sum(p[p_mask] * np.log2(p[p_mask] / m[p_mask])))
    kl_qm = float(np.sum(q[q_mask] * np.log2(q[q_mask] / m[q_mask])))
    js_div = 0.5 * (kl_pm + kl_qm)
    return float(np.clip(js_div, 0.0, 1.0))


def calculate_categorical_psi(
    reference: Any,
    current: Any,
    eps: float = LAPLACE_EPS,
) -> float:
    """Calcula PSI sobre la union ordenada de niveles de una variable categorica."""
    if eps <= 0.0:
        raise ValueError("El parametro de suavizado eps debe ser positivo.")

    ref = _to_clean_str_array(reference, "reference")
    cur = _to_clean_str_array(current, "current")

    categories = sorted(set(ref.tolist()) | set(cur.tolist()))
    ref_series = pd.Series(ref)
    cur_series = pd.Series(cur)

    ref_counts = np.array([int((ref_series == cat).sum()) for cat in categories], dtype=float)
    cur_counts = np.array([int((cur_series == cat).sum()) for cat in categories], dtype=float)

    ref_prop = ref_counts / float(ref_counts.sum())
    cur_prop = cur_counts / float(cur_counts.sum())

    ref_smooth = (ref_prop + eps) / float(np.sum(ref_prop + eps))
    cur_smooth = (cur_prop + eps) / float(np.sum(cur_prop + eps))

    psi = float(np.sum((cur_smooth - ref_smooth) * np.log(cur_smooth / ref_smooth)))
    return max(0.0, psi)


def calculate_chi2_test(
    reference: Any,
    current: Any,
    alpha: float = 0.001,
) -> dict[str, float | int | bool]:
    """Ejecuta prueba Chi-cuadrado de independencia sobre frecuencias categoricas."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("El nivel de significancia alpha debe estar en (0, 1).")

    ref = _to_clean_str_array(reference, "reference")
    cur = _to_clean_str_array(current, "current")

    categories = sorted(set(ref.tolist()) | set(cur.tolist()))
    if len(categories) < 2:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "dof": 0,
            "drift_detected": False,
        }

    ref_series = pd.Series(ref)
    cur_series = pd.Series(cur)
    contingency = np.vstack(
        [
            [int((ref_series == cat).sum()) for cat in categories],
            [int((cur_series == cat).sum()) for cat in categories],
        ]
    )

    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
    return {
        "statistic": float(chi2),
        "p_value": float(p_val),
        "dof": int(dof),
        "drift_detected": bool(p_val < alpha),
    }


def evaluate_cohort_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Evalua todas las variables numericas y categoricas de una cohorte frente a la referencia."""
    feature_reports: dict[str, dict[str, Any]] = {}

    for col in numeric_cols:
        psi_val = calculate_psi(reference_df[col], current_df[col], bins=10)
        ks_res = calculate_ks(reference_df[col], current_df[col], alpha=0.001)
        js_val = calculate_js_divergence(reference_df[col], current_df[col], bins=20)
        status = classify_drift_status(psi_val)
        feature_reports[col] = {
            "type": "numeric",
            "psi": round(psi_val, 6),
            "ks_statistic": round(float(ks_res["statistic"]), 6),
            "ks_p_value": float(ks_res["p_value"]),
            "ks_drift_detected": bool(ks_res["drift_detected"]),
            "js_divergence": round(js_val, 6),
            "ref_mean": round(float(reference_df[col].mean()), 4),
            "cur_mean": round(float(current_df[col].mean()), 4),
            "status": status,
        }

    for col in categorical_cols:
        psi_val = calculate_categorical_psi(reference_df[col], current_df[col])
        chi2_res = calculate_chi2_test(reference_df[col], current_df[col], alpha=0.001)
        status = classify_drift_status(psi_val)
        feature_reports[col] = {
            "type": "categorical",
            "psi": round(psi_val, 6),
            "chi2_statistic": round(float(chi2_res["statistic"]), 6),
            "chi2_p_value": float(chi2_res["p_value"]),
            "chi2_drift_detected": bool(chi2_res["drift_detected"]),
            "status": status,
        }

    all_psi = [float(item["psi"]) for item in feature_reports.values()]
    max_psi = max(all_psi)
    mean_psi = float(np.mean(all_psi))
    top_feature = max(feature_reports.items(), key=lambda kv: float(kv[1]["psi"]))[0]
    cohort_status = classify_drift_status(max_psi)

    n_critical = sum(1 for item in feature_reports.values() if item["status"] == "CRITICAL")
    n_watch = sum(1 for item in feature_reports.values() if item["status"] == "WATCH")

    return {
        "features": feature_reports,
        "max_feature_psi": round(max_psi, 6),
        "mean_feature_psi": round(mean_psi, 6),
        "top_drifted_feature": top_feature,
        "n_critical_features": n_critical,
        "n_watch_features": n_watch,
        "feature_drift_status": cohort_status,
        "governance_action": governance_action_for_status(cohort_status),
    }
