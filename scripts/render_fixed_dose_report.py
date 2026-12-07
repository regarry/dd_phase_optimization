"""CPU renderer for fixed-dose evaluation results and enlarged-bead sample overlays."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_fixed_dose(plan_path, study_report=None):
    """Render fixed-dose F1/precision/recall curves, sample overlays, and HTML/Markdown reports."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    root = Path(plan["output"]).resolve()
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))

    # 1. Dose-response curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    doses = plan["doses"]
    for r in results:
        dose_levels = [lv for lv in r["levels"] if lv["dose"] is not None]
        xs = [lv["dose"] for lv in dose_levels]
        f1s = [lv["classes"][1]["f1"] or 0.0 for lv in dose_levels]
        precs = [lv["classes"][1]["precision"] or 0.0 for lv in dose_levels]
        recs = [lv["classes"][1]["recall"] or 0.0 for lv in dose_levels]
        lo = [f1 - lv["bead_f1_ci95"][0] for f1, lv in zip(f1s, dose_levels)]
        hi = [lv["bead_f1_ci95"][1] - f1 for f1, lv in zip(f1s, dose_levels)]
        axes[0].errorbar(xs, f1s, yerr=[lo, hi], marker="o", capsize=3, label=r["run"])
        axes[1].plot(xs, precs, marker="s", label=r["run"])
        axes[2].plot(xs, recs, marker="^", label=r["run"])
    for ax, title, ylabel in zip(
        axes,
        ("Bead F1 (95% bootstrap CI)", "Bead Precision", "Bead Recall"),
        ("F1", "Precision", "Recall"),
    ):
        ax.set(xscale="log", xlabel="Relative incident dose", ylabel=ylabel, title=title, ylim=(0, 1))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Fixed-dose evaluation across relative incident illumination")
    fig.tight_layout()
    fig.savefig(root / "dose_f1_curves.png", dpi=150)
    plt.close(fig)

    # 2. Enlarged-bead sample overlays at 1x and 4x
    for r in results:
        folder = root / r["run"]
        sample_files = [folder / name for name in ("dose_1_sample.npz", "dose_4_sample.npz", "auto_sample.npz") if (folder / name).exists()]
        if not sample_files:
            continue
        sfig, saxes = plt.subplots(len(sample_files), 1, figsize=(14, 3.5 * len(sample_files)), squeeze=False)
        for ax, sf in zip(saxes[:, 0], sample_files):
            with np.load(sf) as d:
                cam = np.squeeze(d["camera_adu"])
                truth = np.squeeze(d["target"]) == 1
                pred = np.squeeze(d["prediction"]) == 1
            lo_v, hi_v = np.percentile(cam, [1, 99.8])
            ax.imshow(cam, cmap="gray", aspect="auto", vmin=lo_v, vmax=hi_v)
            for mask, color, label, marker in ((truth & pred, "lime", "TP", "o"), (truth & ~pred, "red", "FN", "x"), (~truth & pred, "cyan", "FP", "+")):
                yy, xx = np.where(mask)
                ax.scatter(xx, yy, c=color, label=label, marker=marker, s=24)
            ax.legend(fontsize=8)
            ax.set(title=f"{r['run']} | {sf.stem}", xlabel="Camera x (px)", ylabel="Camera y (px)")
        sfig.tight_layout()
        sfig.savefig(folder / "dose_sample_overlays.png", dpi=150)
        plt.close(sfig)

    # 3. Markdown + HTML summary
    lines = [
        "# Fixed-Dose Evaluation Report",
        "",
        "| Run | Dose | Bead F1 | Precision | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        for lv in r["levels"]:
            c = lv["classes"][1]
            f1 = f"{c['f1']:.4f}" if c["f1"] is not None else "n/a"
            pr = f"{c['precision']:.4f}" if c["precision"] is not None else "n/a"
            rc = f"{c['recall']:.4f}" if c["recall"] is not None else "n/a"
            lines.append(f"| {r['run']} | {lv['level']} | {f1} | {pr} | {rc} |")
    lines += ["", "![Fixed-dose curves](dose_f1_curves.png)", ""]
    (root / "FIXED_DOSE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    html = [
        "<!doctype html><meta charset='utf-8'><title>Fixed-Dose Report</title>",
        "<style>body{font:16px system-ui;margin:24px}img{max-width:100%}table{border-collapse:collapse}td,th{border:1px solid #999;padding:5px}</style>",
        "<h1>Fixed-Dose Evaluation Report</h1><img src='dose_f1_curves.png'>",
        "<table><tr><th>Run</th><th>Level</th><th>Bead F1</th><th>Precision</th><th>Recall</th></tr>",
    ]
    for r in results:
        for lv in r["levels"]:
            c = lv["classes"][1]
            html.append(
                f"<tr><td>{r['run']}</td><td>{lv['level']}</td>"
                f"<td>{c['f1'] or 0:.4f}</td><td>{c['precision'] or 0:.4f}</td><td>{c['recall'] or 0:.4f}</td></tr>"
            )
    html.append("</table>")
    for r in results:
        if (root / r["run"] / "dose_sample_overlays.png").exists():
            html.append(f"<h2>{r['run']}</h2><img src='{r['run']}/dose_sample_overlays.png'>")
    (root / "fixed_dose_report.html").write_text("\n".join(html), encoding="utf-8")

    if study_report is not None:
        index = Path(study_report) / "index.html"
        if index.is_file():
            txt = index.read_text(encoding="utf-8")
            link = "<p><a href='fixed_dose/fixed_dose_report.html'>Fixed-Dose Evaluation Report</a></p>"
            if link not in txt:
                txt = txt.replace("<h1>", link + "<h1>", 1)
                index.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--study-report", type=Path)
    a = p.parse_args()
    render_fixed_dose(a.plan, a.study_report)
