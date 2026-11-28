#!/usr/bin/env python3
"""Figures for the Cook membrane convergence study (reads convergence.json only).

Produces (into --out, default artifacts/cook_membrane_convergence):
  fig1_convergence_uy_mid.png   uy_mid vs element count (log-log) + reference line
  fig2_error_uy_mid.png         relative error vs level (log-log) + 3 % gate
  fig3_inter_element_spread.png inter-element relative spread vs level
  fig4_stress_probe.png         von Mises probe convergence (finest-3 GCI bars + values)

Every number is read from convergence.json (zero hand-copying).
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PARTY_STYLE = {
    "tensorfem_q4": {"color": "tab:blue", "marker": "o", "label": "TensorFEM Q4 (production)"},
    "skfem_quad2": {"color": "tab:red", "marker": "s", "label": "scikit-fem Quad2 (3rd-party)"},
    "tensorfem_q8": {"color": "tab:green", "marker": "^", "label": "TensorFEM Q8 (in-repo indep.)"},
}
PROBE_LABELS = ["p1", "p2", "p3", "p4", "p5"]


def _levels_values(results, party, metric):
    by = results.get(party, {})
    lv = sorted(int(k) for k in by)
    vals = []
    for k in lv:
        e = by[str(k)]
        if metric == "uy_mid":
            vals.append(float(e["uy_mid"]))
        elif metric == "vm_max_nodal":
            vals.append(float(e["vm_max_nodal"]))
        else:
            lab = metric.split(".")[1]
            vals.append(float(e["vm_probe"][lab]["von_mises"]))
    nelem = [int(by[str(k)]["nelem"]) for k in lv]
    return lv, vals, nelem


def fig1(payload, out):
    ref = payload["spec"]["reference_uy_mid"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for party in payload["parties"]:
        lv, vals, nelem = _levels_values(payload["results"], party, "uy_mid")
        st = PARTY_STYLE[party]
        ax.loglog(nelem, vals, marker=st["marker"], color=st["color"], label=st["label"])
    ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"Cook (1974) reference = {ref}")
    ax.set_xlabel("element count")
    ax.set_ylabel("u_y at loaded-edge midpoint (48, 52)")
    ax.set_title("Cook membrane: displacement convergence vs mesh size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig2(payload, out):
    ref = payload["spec"]["reference_uy_mid"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for party in payload["parties"]:
        lv, vals, nelem = _levels_values(payload["results"], party, "uy_mid")
        err = [abs(v - ref) / abs(ref) * 100.0 for v in vals]
        st = PARTY_STYLE[party]
        ax.loglog(lv, err, marker=st["marker"], color=st["color"], label=st["label"])
    ax.axhline(3.0, color="k", ls="--", lw=1.2, label="3 % acceptance gate")
    ax.set_xlabel("edge subdivision n (h ~ 1/n)")
    ax.set_ylabel("relative error of u_y [%]")
    ax.set_title("Cook membrane: displacement error vs mesh level")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig3(payload, out):
    ie = payload["inter_element"]["uy_mid"]
    per = ie.get("per_level", {})
    lv = [int(k) for k in sorted(per, key=int)]
    spread = [per[str(k)]["relative_spread"] * 100.0 for k in lv]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(lv, spread, marker="D", color="tab:purple", lw=2)
    for x, y in zip(lv, spread):
        ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("edge subdivision n")
    ax.set_ylabel("max relative spread across parties [%]")
    ax.set_title("Cook membrane: inter-element difference (u_y) vs mesh level")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig4(payload, out):
    # finest-3 GCI of the five stress probes, per party (bar chart)
    parties = payload["parties"]
    gci = {p: [] for p in parties}
    for lab in PROBE_LABELS:
        for p in parties:
            c = payload["convergence"][p][f"vm_probe.{lab}"]
            g = c.get("gci_fine_relative")
            gci[p].append(g * 100.0 if g is not None else float("nan"))
    x = np.arange(len(PROBE_LABELS))
    w = 0.8 / len(parties)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, p in enumerate(parties):
        st = PARTY_STYLE[p]
        ax.bar(x + (i - (len(parties) - 1) / 2) * w, gci[p], width=w,
               color=st["color"], label=st["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"probe {l}" for l in PROBE_LABELS])
    ax.set_ylabel("GCI (finest, relative) [%]")
    ax.set_title("Cook membrane: stress-probe GCI across element types")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "convergence.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "..", "artifacts",
                                                  "cook_membrane_convergence"))
    args = ap.parse_args(argv)
    with open(args.json) as fh:
        payload = json.load(fh)
    outdir = os.path.abspath(args.out)
    os.makedirs(outdir, exist_ok=True)
    fig1(payload, os.path.join(outdir, "fig1_convergence_uy_mid.png"))
    fig2(payload, os.path.join(outdir, "fig2_error_uy_mid.png"))
    fig3(payload, os.path.join(outdir, "fig3_inter_element_spread.png"))
    fig4(payload, os.path.join(outdir, "fig4_stress_probe.png"))
    print("wrote figures to", outdir)
    return outdir


if __name__ == "__main__":
    main()
