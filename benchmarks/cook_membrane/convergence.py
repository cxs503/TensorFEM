#!/usr/bin/env python3
"""Mesh convergence and element comparison for the Cook membrane (research-plan task 2).

Research-plan topic: ``cook-membrane-stress-recovery``.  This is the *convergence* leg of
the plan (task 1, the reference transcription into ``anchor.json``, is a separate
mission).  The external anchor for every accuracy statement is the published Cook (1974)
loaded-edge-midpoint deflection ``23.96`` -- the same constant the in-repo independent
Q8 reference already carries (``tensorfem.cook_stress_reference.PUBLISHED_RESPONSE``).

What is computed
----------------
* >= 4 h-refinement levels (default 8, 16, 32, 64; ratio 2) on the *same* bilinearly
  mapped trapezoid;
* >= 2 element types, run through independent kernels:

  ==================  ==========================================================
  party              kernel
  ==================  ==========================================================
  ``tensorfem_q4``   TensorFEM production Q4 (bilinear, 2x2 Gauss)
  ``skfem_quad2``    scikit-fem ``ElementQuad2`` (biquadratic, third-party)
  ``tensorfem_q8``   in-repo *independent* Q8 serendipity (3x3 Gauss) cross-check
  ==================  ==========================================================

* per (party, level): ``uy_mid`` (loaded-edge midpoint deflection), ``vm_max_nodal``
  (max von Mises of the party's continuous nodal stress field) and ``vm_probe`` (von
  Mises at five fixed interior material points, non-aligned offset);
* per (party, metric): observed convergence order, Richardson extrapolated value and
  Roache GCI from the three finest levels;
* inter-element differences: relative spread of ``uy_mid`` / ``vm_max_nodal`` /
  ``vm_probe`` across parties at every level.

Machine-judged criteria (each PASS / FAIL / honest-FAIL, never overwritten)
---------------------------------------------------------------------------
1. finest-level ``uy_mid`` relative deviation from the external anchor <= 3 %;
2. convergence order and Richardson/GCI extrapolated value reported;
3. inter-element differences quantified.

Usage
-----
    PYTHONPATH=src python benchmarks/cook_membrane/convergence.py \
        --parties tensorfem_q4,skfem_quad2,tensorfem_q8 --levels 8,16,32,64 \
        --out benchmarks/cook_membrane/convergence.json

Raw (party, level) results are merged incrementally so a batch can be re-run or
extended; the analysis + verdict block is recomputed from the merged raw table on
every write.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cook_membrane_xval as xval  # noqa: E402  (party runners + spec constants)
from tensorfem import cook_stress_reference as csr  # noqa: E402  (richardson + anchor)

REFERENCE = float(csr.PUBLISHED_RESPONSE)  # 23.96, Cook (1974) loaded-edge midpoint
PROBE_LABELS = [f"p{k + 1}" for k in range(len(xval.CANONICAL_POINTS))]
#: metrics that carry a convergence statement (displacement + stress probes + nodal max)
CONVERGENCE_METRICS = ["uy_mid", "vm_max_nodal"] + [f"vm_probe.{lab}" for lab in PROBE_LABELS]


# --------------------------------------------------------------------------------------
# metric extraction
# --------------------------------------------------------------------------------------
def _metric_vector(entry: dict) -> dict:
    """Flatten a party/level entry into the scalar metrics tracked for convergence."""
    out = {
        "uy_mid": float(entry["uy_mid"]),
        "vm_max_nodal": float(entry["vm_max_nodal"]),
    }
    for lab in PROBE_LABELS:
        out[f"vm_probe.{lab}"] = float(entry["vm_probe"][lab]["von_mises"])
    return out


def _run_party(party: str, level: int) -> dict:
    runner = xval.RUNNERS[party]
    t0 = time.time()
    entry = runner(level)
    entry["wall_s"] = round(time.time() - t0, 3)
    return entry


# --------------------------------------------------------------------------------------
# convergence analysis
# --------------------------------------------------------------------------------------
def _series(entry_by_level: dict, metric: str) -> tuple[list[int], list[float]]:
    levels = sorted(int(k) for k in entry_by_level)
    values = [_metric_vector(entry_by_level[str(k)])[metric] for k in levels]
    return levels, values


def _convergence(entry_by_level: dict, metric: str) -> dict:
    """Observed order / Richardson extrapolation / GCI from the three finest levels."""
    levels, values = _series(entry_by_level, metric)
    if len(levels) < 3:
        return {"status": "insufficient_levels", "levels_needed": 3, "have": len(levels)}
    l3, v3 = levels[-3:], values[-3:]
    rich = csr.richardson(v3, l3)
    finest = values[-1]
    return {
        "status": "ok",
        "levels": l3,
        "values": v3,
        "observed_order": rich["observed_order"],
        "order_source": rich["order_source"],
        "extrapolated": rich["extrapolated"],
        "gci_fine_relative": rich["gci_fine_relative"],
        "finest_value": finest,
        "extrapolation_shift_relative": (
            abs(rich["extrapolated"] - finest) / abs(finest) if finest else None
        ),
    }


def _inter_element(results: dict, levels: list[int], metric: str) -> dict:
    """Relative spread of a metric across parties at each level (pairwise max)."""
    per_level = {}
    for lv in levels:
        vals = {}
        for party, by_level in results.items():
            if str(lv) in by_level:
                vals[party] = _metric_vector(by_level[str(lv)])[metric]
        if len(vals) >= 2:
            v = np.array(list(vals.values()), dtype=np.float64)
            spread = float((v.max() - v.min()) / abs(v.min()))
            per_level[str(lv)] = {
                "values": {p: float(x) for p, x in vals.items()},
                "relative_spread": spread,
            }
    if not per_level:
        return {"status": "insufficient_parties"}
    spreads = [d["relative_spread"] for d in per_level.values()]
    return {
        "status": "ok",
        "per_level": per_level,
        "max_relative_spread": float(max(spreads)),
        "mean_relative_spread": float(sum(spreads) / len(spreads)),
    }


# --------------------------------------------------------------------------------------
# verdicts
# --------------------------------------------------------------------------------------
def _verdicts(results: dict, levels: list[int], convergence: dict, inter: dict) -> dict:
    finest = str(max(levels))
    # criterion 1: finest-level uy_mid deviation from the external anchor <= 3 %
    c1 = {}
    for party, by_level in results.items():
        if finest in by_level:
            val = _metric_vector(by_level[finest])["uy_mid"]
            err = abs(val - REFERENCE) / abs(REFERENCE)
            c1[party] = {
                "finest_level": int(finest),
                "uy_mid": val,
                "reference": REFERENCE,
                "relative_error": err,
                "pass_3pct": bool(err <= 0.03),
            }
    # production path is the headline criterion-1 statement
    headline = c1.get("tensorfem_q4") or (next(iter(c1.values())) if c1 else None)
    c1_pass = bool(headline and headline["pass_3pct"])

    # criterion 2: convergence order + GCI extrapolation reported for the displacement
    disp = convergence.get("tensorfem_q4", {}).get("uy_mid", {})
    c2_pass = disp.get("status") == "ok" and disp.get("gci_fine_relative") is not None

    # criterion 3: inter-element differences quantified
    c3_pass = inter.get("uy_mid", {}).get("status") == "ok"

    return {
        "reference_uy_mid": REFERENCE,
        "reference_source": "Cook (1974) J. Struct. Div. ASCE 100(ST9); in-repo constant "
                            "tensorfem.cook_stress_reference.PUBLISHED_RESPONSE",
        "criterion_1_finest_displacement_within_3pct": {
            "pass": c1_pass,
            "headline_party": "tensorfem_q4" if "tensorfem_q4" in c1 else (
                next(iter(c1)) if c1 else None),
            "headline": headline,
            "per_party": c1,
        },
        "criterion_2_convergence_order_and_gci_reported": {
            "pass": c2_pass,
            "production_uy_mid": disp,
        },
        "criterion_3_inter_element_difference_quantified": {
            "pass": c3_pass,
            "uy_mid": inter.get("uy_mid", {}),
        },
        "overall": bool(c1_pass and c2_pass and c3_pass),
    }


# --------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------
def _load_previous(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


def build_payload(results: dict, levels: list[int], parties: list[str]) -> dict:
    convergence = {}
    for party, by_level in results.items():
        convergence[party] = {m: _convergence(by_level, m) for m in CONVERGENCE_METRICS}
    inter = {m: _inter_element(results, levels, m) for m in CONVERGENCE_METRICS}
    verdicts = _verdicts(results, levels, convergence, inter)
    return {
        "case_id": "cook-membrane-convergence",
        "research_plan_topic": "cook-membrane-stress-recovery",
        "task": "task-2 mesh convergence and element comparison",
        "spec": {
            "corners": xval.CORNERS.tolist(),
            "young": xval.YOUNG,
            "poisson": xval.POISSON,
            "thickness": xval.THICKNESS,
            "resultant": xval.RESULTANT,
            "traction_y": xval.TRACTION_Y,
            "midpoint": list(xval.MIDPOINT),
            "reference_uy_mid": REFERENCE,
            "reference_source": "Cook (1974) J. Struct. Div. ASCE 100(ST9)",
            "probe_offset": list(xval.PROBE_OFFSET),
            "canonical_points": [list(p) for p in xval.CANONICAL_POINTS],
        },
        "levels": levels,
        "parties": parties,
        "results": results,
        "convergence": convergence,
        "inter_element": inter,
        "verdicts": verdicts,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parties", default="tensorfem_q4,skfem_quad2,tensorfem_q8")
    parser.add_argument("--levels", default="8,16,32,64")
    parser.add_argument("--out", default=os.path.join(_HERE, "convergence.json"))
    parser.add_argument("--only-missing", action="store_true",
                        help="skip (party, level) pairs already present in --out")
    args = parser.parse_args(argv)

    levels = [int(v) for v in args.levels.split(",") if v.strip()]
    parties = [p.strip() for p in args.parties.split(",") if p.strip()]

    previous = _load_previous(args.out)
    results = previous.get("results", {})
    for party in parties:
        results.setdefault(party, {})

    for party in parties:
        for level in levels:
            key = str(level)
            if args.only_missing and key in results[party]:
                print(f"{party:14s} n={level:3d} (cached)", flush=True)
                continue
            entry = _run_party(party, level)
            results[party][key] = entry
            _write(args.out, results, levels, parties)
            mv = _metric_vector(entry)
            print(f"{party:14s} n={level:3d} ndof={entry['ndof']:6d} "
                  f"uy_mid={mv['uy_mid']:.6f} vm_max_nodal={mv['vm_max_nodal']:.6f} "
                  f"({entry['wall_s']:.1f}s)", flush=True)

    _write(args.out, results, levels, parties)
    payload = build_payload(results, levels, parties)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    v = payload["verdicts"]
    print("\n=== verdicts ===")
    print("c1 finest<=3%:", v["criterion_1_finest_displacement_within_3pct"]["pass"])
    print("c2 order+gci :", v["criterion_2_convergence_order_and_gci_reported"]["pass"])
    print("c3 inter-elem:", v["criterion_3_inter_element_difference_quantified"]["pass"])
    print("overall      :", v["overall"])
    print("wrote", args.out)
    return 0


def _write(out_path, results, levels, parties):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = build_payload(results, levels, parties)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
