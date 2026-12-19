"""CSV and PDF report generation (ReportLab, no extra plotting dependency)."""
import io
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

from .tissues import get_tissue

TITLES = {"ph": "pH", "do": "Dissolved oxygen (mg/L)", "temp": "Temperature (C)", "flow": "Flow (uL/min)"}


def readings_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _chart(df, p, target, opt):
    d = Drawing(170 * mm, 50 * mm)
    step = max(1, len(df) // 300)
    sub = df.iloc[::step]
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 28, 14, 440, 100
    lp.data = [list(zip(sub["t"], sub[p])), [(sub["t"].iloc[0], target), (sub["t"].iloc[-1], target)]]
    lp.lines[0].strokeColor = colors.HexColor("#0e9f77"); lp.lines[0].strokeWidth = 1.2
    lp.lines[1].strokeColor = colors.HexColor("#888888"); lp.lines[1].strokeDashArray = (3, 2)
    lp.yValueAxis.valueMin = min(sub[p].min(), opt.lo) - 0.05 * abs(target)
    lp.yValueAxis.valueMax = max(sub[p].max(), opt.hi) + 0.05 * abs(target)
    lp.xValueAxis.labelTextFormat = "%d"; lp.yValueAxis.labelTextFormat = "%.2f"
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    d.add(lp)
    d.add(String(28, 122, TITLES[p] + "  (dashed = target; x = simulated seconds)", fontSize=8))
    return d


def experiment_pdf(exp, df, m, summary_text, alerts, actions, insights=None) -> bytes:
    tissue = get_tissue(exp.tissue)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    st = getSampleStyleSheet()
    el = [Paragraph(f"Organ-on-Chip Experiment Report: {exp.name}", st["Title"]),
          Paragraph(f"Tissue: {tissue.label} | Scenario: {exp.scenario} | Control: {exp.mode} | "
                    f"Created: {exp.created_at:%Y-%m-%d %H:%M} UTC", st["Normal"]),
          Spacer(1, 6), Paragraph("Summary", st["Heading2"]), Paragraph(summary_text, st["BodyText"])]
    if m.get("parameters"):
        rows = [["Parameter", "Target", "Mean", "Min", "Max", "In optimal %", "In safe %"]]
        for p, v in m["parameters"].items():
            rows.append([TITLES[p], v["target"], v["mean"], v["min"], v["max"], v["time_in_optimal_pct"], v["time_in_safe_pct"]])
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d3a")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.grey)]))
        el += [Spacer(1, 8), Paragraph("Parameter statistics", st["Heading2"]), t,
               Spacer(1, 6), Paragraph(f"Stability score: <b>{m['stability_score']}%</b> | Alerts: {m['alerts']['total']} | "
                                       f"Interventions: {m['interventions']} | AI anomaly share: {m['anomaly_pct']}%", st["Normal"])]
    if len(df) > 2:
        el.append(Paragraph("Graphs", st["Heading2"]))
        for p in ("ph", "do", "temp", "flow"):
            el.append(KeepTogether([_chart(df, p, tissue.target(p), tissue.ranges(p)[0])]))
    if alerts:
        el.append(Paragraph("Alerts (first 25)", st["Heading2"]))
        for a in alerts[:25]:
            el.append(Paragraph(f"t={a.t:.0f}s [{a.severity}] {a.message}", st["BodyText"]))
    if actions:
        el.append(Paragraph("Controller interventions (first 25)", st["Heading2"]))
        for a in actions[:25]:
            el.append(Paragraph(f"t={a.t:.0f}s {a.actuator} -> {a.value:.2f}: {a.reason}", st["BodyText"]))
    el.append(Spacer(1, 8))
    el.append(Paragraph(f"<i>{tissue.source_note}</i>", st["Normal"]))
    doc.build(el)
    return buf.getvalue()
