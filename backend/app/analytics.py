"""Experiment intelligence: per-experiment metrics, summaries and scenario comparison."""
import pandas as pd
from .tissues import get_tissue, PARAMS


def metrics(exp, df: pd.DataFrame, alerts: list, actions: list) -> dict:
    tissue = get_tissue(exp.tissue)
    out = {"samples": int(len(df)), "duration_s": float(df["t"].max()) if len(df) else 0.0, "parameters": {}}
    if df.empty:
        return out
    ranges_ok = []
    for p in PARAMS:
        opt, safe = tissue.ranges(p)
        s = df[p]
        tir = float(((s >= opt.lo) & (s <= opt.hi)).mean() * 100)
        safe_pct = float(((s >= safe.lo) & (s <= safe.hi)).mean() * 100)
        out["parameters"][p] = {
            "mean": round(float(s.mean()), 3), "std": round(float(s.std() or 0), 3),
            "min": round(float(s.min()), 3), "max": round(float(s.max()), 3),
            "target": tissue.target(p), "mean_abs_deviation": round(float((s - tissue.target(p)).abs().mean()), 3),
            "time_in_optimal_pct": round(tir, 1), "time_in_safe_pct": round(safe_pct, 1)}
        ranges_ok.append(tir)
    out["stability_score"] = round(sum(ranges_ok) / len(ranges_ok), 1)
    out["anomaly_pct"] = round(float(df["is_anomaly"].mean() * 100), 2)
    out["alerts"] = {"total": len(alerts), "critical": sum(a.severity == "critical" for a in alerts),
                     "warning": sum(a.severity == "warning" for a in alerts)}
    out["interventions"] = len(actions)
    return out


def summarize(exp, m: dict) -> str:
    if not m.get("samples"):
        return "No data recorded."
    worst = min(m["parameters"].items(), key=lambda kv: kv[1]["time_in_optimal_pct"])
    txt = (f"{exp.name}: {m['duration_s']/60:.1f} simulated min of {exp.tissue} tissue under '{exp.scenario}' "
           f"({exp.mode} control). Overall stability {m['stability_score']}%. "
           f"Least stable parameter: {worst[0]} ({worst[1]['time_in_optimal_pct']}% in optimal band, "
           f"range {worst[1]['min']}-{worst[1]['max']}). "
           f"{m['alerts']['total']} alerts ({m['alerts']['critical']} critical), "
           f"{m['interventions']} controller interventions, AI anomaly share {m['anomaly_pct']}%.")
    return txt


def compare(items: list[tuple]) -> dict:
    """items: [(exp, metrics)] -> side-by-side table, deltas vs. first, and narrative."""
    base_exp, base = items[0]
    rows, notes = [], []
    for exp, m in items:
        rows.append({"experiment_id": exp.id, "name": exp.name, "scenario": exp.scenario, "mode": exp.mode,
                     "tissue": exp.tissue, "stability_score": m.get("stability_score"),
                     "alerts": m.get("alerts", {}).get("total"), "interventions": m.get("interventions"),
                     "anomaly_pct": m.get("anomaly_pct"),
                     "time_in_optimal_pct": {p: v["time_in_optimal_pct"] for p, v in m.get("parameters", {}).items()}})
        if exp is base_exp or not m.get("samples") or not base.get("samples"):
            continue
        d = round(m["stability_score"] - base["stability_score"], 1)
        notes.append(f"'{exp.name}' ({exp.scenario}/{exp.mode}) vs '{base_exp.name}': stability {d:+.1f} pts, "
                     f"alerts {m['alerts']['total'] - base['alerts']['total']:+d}, "
                     f"interventions {m['interventions'] - base['interventions']:+d}.")
        for p in PARAMS:
            dp = m["parameters"][p]["time_in_optimal_pct"] - base["parameters"][p]["time_in_optimal_pct"]
            if abs(dp) >= 10:
                notes.append(f"  {p}: time in optimal band {dp:+.0f} pts.")
    best = max(rows, key=lambda r: r["stability_score"] or 0)
    return {"rows": rows, "narrative": notes, "most_stable": best["experiment_id"]}
