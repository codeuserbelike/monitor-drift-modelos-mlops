"""Generacion de graficos ejecutivos de alta resolucion para monitoreo de drift MLOps."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEATURE_LABELS: dict[str, str] = {
    "ingreso_mensual_cop": "Ingreso Mensual (COP)",
    "utilizacion_cupo": "Utilizacion de Cupo",
    "ratio_endeudamiento": "Ratio de Endeudamiento",
    "antiguedad_meses": "Antiguedad Crediticia (meses)",
    "tasa_referencia_ea": "Tasa de Referencia (% E.A.)",
    "consultas_bureau_90d": "Consultas Bureau (90d)",
    "canal_origen": "Canal de Origen",
    "segmento_cliente": "Segmento de Cliente",
}

FEATURE_UNITS_TRANSFORM: dict[str, tuple[float, str]] = {
    "ingreso_mensual_cop": (1_000_000.0, "Millones COP"),
    "utilizacion_cupo": (0.01, "Porcentaje (%)"),
    "ratio_endeudamiento": (0.01, "Porcentaje (%)"),
    "antiguedad_meses": (1.0, "Meses"),
    "tasa_referencia_ea": (1.0, "Tasa Efectiva Anual (%)"),
    "consultas_bureau_90d": (1.0, "Numero de consultas"),
}


def _apply_executive_style() -> None:
    """Configura parametros tipograficos y esteticos limpios para reportes bancarios."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "axes.titlecolor": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
        }
    )


def plot_psi_evolution(summary: dict[str, Any], out_path: Path) -> Path:
    """Genera 01_evolucion_psi_por_variable.png con evolucion mensual de PSI y umbrales SR 11-7."""
    _apply_executive_style()
    monthly = summary["monthly_monitoring"]
    cohorts = ["M1", "M2", "M3", "M4", "M5"]
    x_labels = [f"{c}\n({monthly[c]['period']})" for c in cohorts]
    x_idx = np.arange(len(cohorts))

    m5_features = monthly["M5"]["feature_drift"]["features"]
    ranked_features = sorted(
        m5_features.keys(),
        key=lambda col: float(m5_features[col]["psi"]),
        reverse=True,
    )[:4]

    palette = ["#1D4ED8", "#7C3AED", "#0D9488", "#EA580C"]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)

    max_y = 0.40
    for idx, feat in enumerate(ranked_features):
        vals = [float(monthly[c]["feature_drift"]["features"][feat]["psi"]) for c in cohorts]
        max_y = max(max_y, max(vals))
        ax.plot(
            x_idx,
            vals,
            marker="o",
            linewidth=2.3,
            markersize=6.5,
            color=palette[idx],
            label=FEATURE_LABELS.get(feat, feat),
        )

    score_vals = [float(monthly[c]["score_drift"]["psi"]) for c in cohorts]
    max_y = max(max_y, max(score_vals))
    ax.plot(
        x_idx,
        score_vals,
        marker="s",
        linewidth=2.8,
        markersize=7.0,
        linestyle="-.",
        color="#BE123C",
        label="Score Predicho del Modelo (PD)",
    )

    y_upper = max_y * 1.18
    ax.axhspan(0.0, 0.10, color="#DCFCE7", alpha=0.38, zorder=0)
    ax.axhspan(0.10, 0.25, color="#FEF3C7", alpha=0.45, zorder=0)
    ax.axhspan(0.25, y_upper, color="#FFE4E6", alpha=0.35, zorder=0)

    ax.axhline(0.10, color="#D97706", linestyle="--", linewidth=1.6, label="Umbral WATCH (PSI = 0.10)")
    ax.axhline(0.25, color="#DC2626", linestyle="--", linewidth=1.8, label="Umbral CRITICAL (PSI = 0.25)")

    for i, val in enumerate(score_vals):
        if i < 3:
            xy_offset = (0, 10)
        elif i == 3:
            xy_offset = (16, -15)
        else:
            xy_offset = (0, -16)
        ax.annotate(
            f"{val:.2f}",
            (x_idx[i], val),
            textcoords="offset points",
            xytext=xy_offset,
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#9F1239",
        )

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontweight="bold")
    ax.set_ylim(0.0, y_upper)
    ax.set_ylabel("Population Stability Index (PSI)")
    ax.set_title(
        "Banco Andino Digital — Evolucion Mensual de Drift (PSI) por Variable y Score (M1..M5)",
        fontweight="bold",
        pad=14,
    )
    ax.grid(True, axis="y", alpha=0.7)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9.2,
        ncol=2,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_baseline_vs_drift_distributions(
    summary: dict[str, Any],
    m0_ref: pd.DataFrame,
    m5_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Genera 02_distribucion_baseline_vs_drift.png comparando M0_ref vs M5 en las 2 variables mas desplazadas."""
    _apply_executive_style()
    m5_features = summary["monthly_monitoring"]["M5"]["feature_drift"]["features"]
    numeric_candidates = [
        col for col, meta in m5_features.items() if meta["type"] == "numeric"
    ]
    top_two = sorted(
        numeric_candidates,
        key=lambda col: float(m5_features[col]["psi"]),
        reverse=True,
    )[:2]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7), dpi=220)

    for ax, col in zip(axes, top_two):
        meta = m5_features[col]
        scale_div, unit_label = FEATURE_UNITS_TRANSFORM.get(col, (1.0, col))
        ref_vals = m0_ref[col].to_numpy(dtype=float) / scale_div
        cur_vals = m5_df[col].to_numpy(dtype=float) / scale_div

        low = float(min(np.percentile(ref_vals, 0.5), np.percentile(cur_vals, 0.5)))
        high = float(max(np.percentile(ref_vals, 99.5), np.percentile(cur_vals, 99.5)))
        bins = np.linspace(low, high, 28)

        ax.hist(
            ref_vals,
            bins=bins,
            density=True,
            alpha=0.52,
            color="#2563EB",
            edgecolor="#1E40AF",
            linewidth=0.8,
            label=f"M0 Baseline (media: {np.mean(ref_vals):.2f})",
        )
        ax.hist(
            cur_vals,
            bins=bins,
            density=True,
            alpha=0.52,
            color="#E11D48",
            edgecolor="#9F1239",
            linewidth=0.8,
            label=f"M5 Drift Severo (media: {np.mean(cur_vals):.2f})",
        )

        ax.axvline(float(np.mean(ref_vals)), color="#1D4ED8", linestyle="--", linewidth=1.8)
        ax.axvline(float(np.mean(cur_vals)), color="#BE123C", linestyle="--", linewidth=1.8)

        p_val = float(meta["ks_p_value"])
        p_txt = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.4f}"
        badge_text = (
            f"PSI = {float(meta['psi']):.3f} ({meta['status']})\n"
            f"KS = {float(meta['ks_statistic']):.3f} ({p_txt})\n"
            f"JS Div = {float(meta['js_divergence']):.3f}"
        )

        y_top = ax.get_ylim()[1]
        ax.set_ylim(0.0, y_top * 1.28)
        ax.text(
            0.97,
            0.95,
            badge_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#FFF1F2",
                "edgecolor": "#F43F5E",
                "linewidth": 1.2,
            },
        )

        ax.set_title(
            f"Desplazamiento en {FEATURE_LABELS.get(col, col)}",
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(unit_label)
        ax.set_ylabel("Densidad Empirica")
        ax.grid(True, alpha=0.65)
        ax.legend(
            loc="upper left",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            fontsize=8.9,
        )

    fig.suptitle(
        "Comparacion de Distribuciones: M0 Referencia vs. M5 Produccion con Covariate Shift",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_performance_decay_and_retraining(summary: dict[str, Any], out_path: Path) -> Path:
    """Genera 03_degradacion_y_reentrenamiento_auc.png mostrando caida en ROC-AUC/Brier y recuperacion Challenger."""
    _apply_executive_style()
    base_perf = summary["baseline"]["performance"]
    monthly = summary["monthly_monitoring"]
    retrain = summary["retraining"]

    stages = ["M0_ref", "M1", "M2", "M3", "M4", "M5"]
    x_idx = np.arange(len(stages))
    x_eval = len(stages)  # Posicion dedicada para M5_eval (Champion vs Challenger)
    all_ticks = np.arange(len(stages) + 1)
    tick_labels = ["M0_ref\n(Base)", "M1\n(OK)", "M2\n(OK)", "M3\n(WATCH)", "M4\n(CRIT)", "M5\n(CRIT)", "M5_eval\n(Holdout)"]

    auc_series = [float(base_perf["roc_auc"])] + [
        float(monthly[c]["performance"]["roc_auc"]) for c in ["M1", "M2", "M3", "M4", "M5"]
    ]
    brier_series = [float(base_perf["brier_score"])] + [
        float(monthly[c]["performance"]["brier_score"]) for c in ["M1", "M2", "M3", "M4", "M5"]
    ]

    champ_eval_auc = float(retrain["champion_on_m5_eval"]["roc_auc"])
    chall_eval_auc = float(retrain["challenger_on_m5_eval"]["roc_auc"])
    champ_eval_brier = float(retrain["champion_on_m5_eval"]["brier_score"])
    chall_eval_brier = float(retrain["challenger_on_m5_eval"]["brier_score"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=220)

    # Panel 1: ROC-AUC
    ax1.axvspan(3.5, 6.4, color="#FFE4E6", alpha=0.40, zorder=0, label="Zona Drift Critico (M4-M5)")
    ax1.plot(
        x_idx,
        auc_series,
        marker="o",
        linewidth=2.5,
        markersize=7,
        color="#1E40AF",
        label="Champion (entrenado en M0)",
    )
    ax1.plot(
        [x_idx[-1], x_eval],
        [auc_series[-1], champ_eval_auc],
        linestyle=":",
        linewidth=1.8,
        color="#DC2626",
    )
    ax1.scatter(
        [x_eval],
        [champ_eval_auc],
        color="#DC2626",
        s=75,
        zorder=5,
        label=f"Champion en M5_eval ({champ_eval_auc:.3f})",
    )
    ax1.scatter(
        [x_eval],
        [chall_eval_auc],
        color="#059669",
        marker="D",
        s=95,
        zorder=6,
        label=f"Challenger Reentrenado ({chall_eval_auc:.3f})",
    )
    ax1.annotate(
        "",
        xy=(x_eval, chall_eval_auc - 0.006),
        xytext=(x_eval, champ_eval_auc + 0.006),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 2.2},
    )

    for i, val in enumerate(auc_series):
        ax1.annotate(
            f"{val:.3f}",
            (x_idx[i], val),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax1.annotate(
        f"+{chall_eval_auc - champ_eval_auc:.3f} AUC",
        (x_eval - 0.12, 0.5 * (chall_eval_auc + champ_eval_auc)),
        ha="right",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#047857",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ECFDF5", "edgecolor": "#10B981"},
    )

    min_auc = min(min(auc_series), champ_eval_auc)
    max_auc = max(max(auc_series), chall_eval_auc)
    ax1.set_ylim(max(0.50, min_auc - 0.06), min(0.98, max_auc + 0.06))
    ax1.set_xticks(all_ticks)
    ax1.set_xticklabels(tick_labels, fontsize=8.8)
    ax1.set_ylabel("ROC-AUC (Mayor es mejor)")
    ax1.set_title("Discriminacion: Degradacion y Recuperacion ROC-AUC", fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.65)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)

    # Panel 2: Brier Score
    ax2.axvspan(3.5, 6.4, color="#FFE4E6", alpha=0.40, zorder=0, label="Zona Drift Critico (M4-M5)")
    ax2.plot(
        x_idx,
        brier_series,
        marker="o",
        linewidth=2.5,
        markersize=7,
        color="#7C2D12",
        label="Champion Brier Score (M0..M5)",
    )
    ax2.plot(
        [x_idx[-1], x_eval],
        [brier_series[-1], champ_eval_brier],
        linestyle=":",
        linewidth=1.8,
        color="#DC2626",
    )
    ax2.scatter(
        [x_eval],
        [champ_eval_brier],
        color="#DC2626",
        s=75,
        zorder=5,
        label=f"Champion en M5_eval ({champ_eval_brier:.3f})",
    )
    ax2.scatter(
        [x_eval],
        [chall_eval_brier],
        color="#059669",
        marker="D",
        s=95,
        zorder=6,
        label=f"Challenger Reentrenado ({chall_eval_brier:.3f})",
    )
    ax2.annotate(
        "",
        xy=(x_eval, chall_eval_brier + 0.004),
        xytext=(x_eval, champ_eval_brier - 0.004),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 2.2},
    )

    for i, val in enumerate(brier_series):
        brier_offset = (-20, 7) if i == 3 else (0, 9)
        ax2.annotate(
            f"{val:.3f}",
            (x_idx[i], val),
            textcoords="offset points",
            xytext=brier_offset,
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#7C2D12",
        )

    ax2.annotate(
        f"{chall_eval_brier - champ_eval_brier:.3f} Brier",
        (x_eval - 0.12, 0.5 * (chall_eval_brier + champ_eval_brier)),
        ha="right",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#047857",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ECFDF5", "edgecolor": "#10B981"},
    )

    min_brier = min(min(brier_series), chall_eval_brier)
    max_brier = max(max(brier_series), champ_eval_brier)
    ax2.set_ylim(max(0.0, min_brier - 0.03), max_brier + 0.04)
    ax2.set_xticks(all_ticks)
    ax2.set_xticklabels(tick_labels, fontsize=8.8)
    ax2.set_ylabel("Brier Score (Menor error es mejor)")
    ax2.set_title("Calibracion: Deterioro por Concept Drift y Correccion", fontweight="bold", pad=10)
    ax2.grid(True, alpha=0.65)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)

    fig.suptitle(
        "Gobierno SR 11-7 — Impacto del Drift en Desempeno y Recuperacion Champion vs. Challenger",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_charts(
    summary: dict[str, Any],
    artifacts: dict[str, Any],
    img_dir: Path,
) -> list[Path]:
    """Genera los 3 graficos ejecutivos en docs/img/ y retorna sus rutas."""
    img_dir.mkdir(parents=True, exist_ok=True)
    p1 = plot_psi_evolution(summary, img_dir / "01_evolucion_psi_por_variable.png")
    p2 = plot_baseline_vs_drift_distributions(
        summary=summary,
        m0_ref=artifacts["m0_ref"],
        m5_df=artifacts["cohorts"]["M5"],
        out_path=img_dir / "02_distribucion_baseline_vs_drift.png",
    )
    p3 = plot_performance_decay_and_retraining(
        summary=summary,
        out_path=img_dir / "03_degradacion_y_reentrenamiento_auc.png",
    )
    return [p1, p2, p3]
