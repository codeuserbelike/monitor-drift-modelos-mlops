"""Exportador de resumen JSON y reporte ejecutivo HTML autocontenido (tema oscuro)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _esc(value: Any) -> str:
    """Escapa de forma segura cualquier valor dinamico para insercion en HTML."""
    return html.escape(str(value), quote=True)


def _fmt(value: Any, decimals: int = 4) -> str:
    """Formatea un numero flotante con decimales fijos y escapa el resultado."""
    return _esc(f"{float(value):.{decimals}f}")


def _pct(value: Any, decimals: int = 2) -> str:
    """Formatea una proporcion en porcentaje y escapa el resultado."""
    return _esc(f"{float(value) * 100.0:.{decimals}f}%")


def _badge_html(status: str) -> str:
    """Construye insignia semaforica HTML escapando el estado."""
    safe_status = _esc(status)
    css_class = "badge-ok"
    if status == "WATCH":
        css_class = "badge-watch"
    elif "CRITICAL" in status:
        css_class = "badge-critical"
    return f'<span class="badge {css_class}">{safe_status}</span>'


def write_json_summary(summary: dict[str, Any], json_path: Path) -> Path:
    """Guarda el resumen completo de monitoreo en formato JSON trazable."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return json_path


def write_html_report(summary: dict[str, Any], html_path: Path) -> Path:
    """Genera reporte ejecutivo HTML oscuro autocontenido alineado con SR 11-7."""
    entity = _esc(summary["entity"])
    framework = _esc(summary["framework"])
    total_records = _esc(f"{int(summary['total_records']):,}")
    base_perf = summary["baseline"]["performance"]
    monthly = summary["monthly_monitoring"]
    retrain = summary["retraining"]

    champ_eval = retrain["champion_on_m5_eval"]
    chall_eval = retrain["challenger_on_m5_eval"]

    monthly_rows: list[str] = []
    monthly_rows.append(
        "<tr>"
        f"<td><strong>{_esc(summary['baseline']['cohort'])}</strong></td>"
        f"<td>{_esc(summary['baseline']['period'])}</td>"
        f"<td>{_esc(summary['baseline']['n_ref'])}</td>"
        "<td>0.0000</td>"
        "<td>0.0000</td>"
        f"<td>{_fmt(base_perf['roc_auc'])}</td>"
        f"<td>{_fmt(base_perf['pr_auc'])}</td>"
        f"<td>{_fmt(base_perf['brier_score'])}</td>"
        f"<td>{_fmt(base_perf['banking_ks'])}</td>"
        f"<td>{_pct(base_perf['observed_default_rate'])}</td>"
        f"<td>{_pct(base_perf['predicted_approval_rate'])}</td>"
        f"<td>{_badge_html('OK')}</td>"
        f"<td>{_esc(summary['baseline']['governance_action'])}</td>"
        "</tr>"
    )

    for cohort_name in ["M1", "M2", "M3", "M4", "M5"]:
        rep = monthly[cohort_name]
        perf = rep["performance"]
        max_feat_psi = rep["feature_drift"]["max_feature_psi"]
        score_psi = rep["score_drift"]["psi"]
        monthly_rows.append(
            "<tr>"
            f"<td><strong>{_esc(cohort_name)}</strong></td>"
            f"<td>{_esc(rep['period'])}</td>"
            f"<td>{_esc(rep['n_samples'])}</td>"
            f"<td>{_fmt(max_feat_psi)}</td>"
            f"<td>{_fmt(score_psi)}</td>"
            f"<td>{_fmt(perf['roc_auc'])}</td>"
            f"<td>{_fmt(perf['pr_auc'])}</td>"
            f"<td>{_fmt(perf['brier_score'])}</td>"
            f"<td>{_fmt(perf['banking_ks'])}</td>"
            f"<td>{_pct(perf['observed_default_rate'])}</td>"
            f"<td>{_pct(perf['predicted_approval_rate'])}</td>"
            f"<td>{_badge_html(str(rep['overall_status']))}</td>"
            f"<td>{_esc(rep['governance_action'])}</td>"
            "</tr>"
        )

    m5_features = monthly["M5"]["feature_drift"]["features"]
    sorted_m5_feats = sorted(
        m5_features.items(),
        key=lambda kv: float(kv[1]["psi"]),
        reverse=True,
    )

    feature_rows: list[str] = []
    for feat_name, meta in sorted_m5_feats:
        if meta["type"] == "numeric":
            stat_txt = f"KS = {float(meta['ks_statistic']):.4f}"
            p_val = float(meta["ks_p_value"])
            js_txt = f"{float(meta['js_divergence']):.4f}"
        else:
            stat_txt = f"Chi2 = {float(meta['chi2_statistic']):.2f}"
            p_val = float(meta["chi2_p_value"])
            js_txt = "N/A (Categorica)"
        p_str = "< 0.0001" if p_val < 1e-4 else f"{p_val:.4f}"

        feature_rows.append(
            "<tr>"
            f"<td><code>{_esc(feat_name)}</code></td>"
            f"<td>{_esc(meta['type'])}</td>"
            f"<td><strong>{_fmt(meta['psi'])}</strong></td>"
            f"<td>{_esc(stat_txt)}</td>"
            f"<td>{_esc(p_str)}</td>"
            f"<td>{_esc(js_txt)}</td>"
            f"<td>{_badge_html(str(meta['status']))}</td>"
            "</tr>"
        )

    m5_gov_psi = _fmt(monthly["M5"]["governing_psi"])
    m5_auc = _fmt(monthly["M5"]["performance"]["roc_auc"])
    base_auc = _fmt(base_perf["roc_auc"])
    chall_auc = _fmt(chall_eval["roc_auc"])
    champ_eval_auc = _fmt(champ_eval["roc_auc"])
    champ_eval_pr = _fmt(champ_eval["pr_auc"])
    champ_eval_brier = _fmt(champ_eval["brier_score"])
    champ_eval_ks = _fmt(champ_eval["banking_ks"])
    chall_eval_pr = _fmt(chall_eval["pr_auc"])
    chall_eval_brier = _fmt(chall_eval["brier_score"])
    chall_eval_ks = _fmt(chall_eval["banking_ks"])
    delta_auc = _esc(f"+{float(retrain['delta_roc_auc']):.4f}")
    delta_brier = _fmt(retrain["delta_brier_score"])
    decision_str = _esc(retrain["decision"])

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Reporte Ejecutivo de Drift MLOps — {entity}</title>
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #111827;
      --panel-border: #1f2937;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok-bg: rgba(16, 185, 129, 0.18);
      --ok-fg: #34d399;
      --watch-bg: rgba(245, 158, 11, 0.2);
      --watch-fg: #fbbf24;
      --crit-bg: rgba(244, 63, 94, 0.22);
      --crit-fg: #fb7185;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 24px;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    header {{
      border-bottom: 1px solid var(--panel-border);
      padding-bottom: 20px;
      margin-bottom: 26px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 16px;
    }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.75rem; color: #ffffff; }}
    h2 {{ margin: 28px 0 14px 0; font-size: 1.2rem; color: var(--accent); }}
    .subtitle {{ color: var(--muted); font-size: 0.95rem; margin: 0; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 26px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 18px 20px;
    }}
    .card-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .card-value {{ font-size: 1.6rem; font-weight: 700; margin-top: 6px; }}
    .card-note {{ color: var(--muted); font-size: 0.84rem; margin-top: 4px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      overflow: hidden;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 11px 13px;
      text-align: left;
      border-bottom: 1px solid var(--panel-border);
    }}
    th {{
      background: #1e293b;
      color: #cbd5e1;
      font-weight: 600;
      font-size: 0.82rem;
      text-transform: uppercase;
    }}
    tr:last-child td {{ border-bottom: none; }}
    code {{
      background: #1e293b;
      padding: 2px 6px;
      border-radius: 4px;
      color: #e2e8f0;
    }}
    .badge {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .badge-watch {{ background: var(--watch-bg); color: var(--watch-fg); }}
    .badge-critical {{ background: var(--crit-bg); color: var(--crit-fg); }}
    .retrain-box {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
      margin-top: 12px;
    }}
    footer {{
      margin-top: 36px;
      padding-top: 16px;
      border-top: 1px solid var(--panel-border);
      color: var(--muted);
      font-size: 0.83rem;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Monitoreo de Drift y Riesgo de Modelos (MLOps) — {entity}</h1>
        <p class="subtitle">Marco de Gobierno: {framework} | Registros Auditados: {total_records} solicitudes</p>
      </div>
      <div>{_badge_html("CRITICAL / RETRAIN_REQUIRED")}</div>
    </header>

    <section class="kpi-grid">
      <div class="card">
        <div class="card-label">ROC-AUC Referencia (M0_ref)</div>
        <div class="card-value">{base_auc}</div>
        <div class="card-note">Modelo Champion calibrado fuera de muestra</div>
      </div>
      <div class="card">
        <div class="card-label">PSI Maximo en M5</div>
        <div class="card-value" style="color: var(--crit-fg);">{m5_gov_psi}</div>
        <div class="card-note">Supera umbral regulatorio CRITICAL (0.25)</div>
      </div>
      <div class="card">
        <div class="card-label">ROC-AUC Champion Degradado (M5)</div>
        <div class="card-value" style="color: var(--watch-fg);">{m5_auc}</div>
        <div class="card-note">Deterioro por Covariate + Concept Drift</div>
      </div>
      <div class="card">
        <div class="card-label">Challenger Reentrenado (M5_eval)</div>
        <div class="card-value" style="color: var(--ok-fg);">{chall_auc} ({delta_auc})</div>
        <div class="card-note">Cambio Brier Score: {delta_brier} | {decision_str}</div>
      </div>
    </section>

    <h2>1. Evolucion Mensual de Estabilidad y Desempeno (M0_ref .. M5)</h2>
    <table>
      <thead>
        <tr>
          <th>Cohorte</th>
          <th>Periodo</th>
          <th>N</th>
          <th>Max Feature PSI</th>
          <th>Score PSI</th>
          <th>ROC-AUC</th>
          <th>PR-AUC</th>
          <th>Brier</th>
          <th>KS Bancario</th>
          <th>Mora Real</th>
          <th>Tasa Aprob.</th>
          <th>Estado</th>
          <th>Accion SR 11-7</th>
        </tr>
      </thead>
      <tbody>
        {"".join(monthly_rows)}
      </tbody>
    </table>

    <h2>2. Diagnostico por Variable en Cohorte Critica M5</h2>
    <table>
      <thead>
        <tr>
          <th>Variable</th>
          <th>Tipo</th>
          <th>PSI</th>
          <th>Estadistico</th>
          <th>Valor-p</th>
          <th>Divergencia JS</th>
          <th>Semaforo</th>
        </tr>
      </thead>
      <tbody>
        {"".join(feature_rows)}
      </tbody>
    </table>

    <h2>3. Evaluacion Champion vs. Challenger en Holdout Retenido (M5_eval)</h2>
    <div class="retrain-box">
      <div class="card">
        <div class="card-label">Champion Congelado (Entrenado en M0_train)</div>
        <div class="card-value" style="color: var(--crit-fg);">ROC-AUC: {champ_eval_auc}</div>
        <div class="card-note">
          PR-AUC: {champ_eval_pr} |
          Brier Score: {champ_eval_brier} |
          KS Bancario: {champ_eval_ks}
        </div>
      </div>
      <div class="card">
        <div class="card-label">Challenger Reentrenado (Ventana M4 + M5_retrain)</div>
        <div class="card-value" style="color: var(--ok-fg);">ROC-AUC: {chall_auc}</div>
        <div class="card-note">
          PR-AUC: {chall_eval_pr} |
          Brier Score: {chall_eval_brier} |
          KS Bancario: {chall_eval_ks}
        </div>
      </div>
    </div>

    <footer>
      Datos 100% sinteticos deterministas (seed=42) generados para {entity}. Reporte auditable bajo lineamientos MRM SR 11-7.
    </footer>
  </div>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path
