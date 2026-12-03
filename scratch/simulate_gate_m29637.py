#!/usr/bin/env python3
"""Simulate maturity_gate.judge() on the m29637 verdict evidence (pre-insert dry run)."""
import json
import pathlib
import re
import subprocess

ECO = "/root/tensor-ecosystem"
PLACEHOLDER_PAT = re.compile(r"NotImplementedError|raise TODO|pass\s*#\s*placeholder|^\s*pass\s*$", re.M)
SCHEME = {
    1: ["tests"],
    2: ["impl_files", "entry", "run_artifacts"],
    3: ["impl_files", "entry", "run_artifacts", "integration_callers"],
    4: ["impl_files", "entry", "run_artifacts", "integration_callers", "benchmark", "repro_cmd"],
    5: ["impl_files", "entry", "run_artifacts", "integration_callers", "benchmark", "repro_cmd", "external_anchor"],
}


def files_exist(paths, audit_mid):
    roots = [ECO, f"/root/tp-agent/work/m{audit_mid}"]
    for p in paths or []:
        p = str(p).strip()
        if not p:
            continue
        try:
            if p.startswith("/") and pathlib.Path(p).exists():
                continue
            if not any((pathlib.Path(r) / p).exists() for r in roots):
                return False
        except OSError:
            return False
    return True


def impl_real(paths, audit_mid):
    roots = [ECO, f"/root/tp-agent/work/m{audit_mid}"]
    ok = 0
    for p in paths or []:
        p = str(p).strip()
        f = pathlib.Path(p) if p.startswith("/") else None
        if f is None or not f.exists():
            f = next((pathlib.Path(r) / p for r in roots if (pathlib.Path(r) / p).exists()), None)
        if f is None or not f.is_file():
            continue
        try:
            txt = f.read_text(errors="ignore")
        except Exception:
            continue
        body = "\n".join(l for l in txt.splitlines() if l.strip() and not l.strip().startswith("#"))
        if len(body) > 40 and len(PLACEHOLDER_PAT.findall(txt)) < 3:
            ok += 1
    return ok > 0


def callers_verified(callers, repo):
    if not callers:
        return False
    c = str(callers[0]).split(":")[0]
    r = subprocess.run(f"grep -rl --include='*.py' -F {json.dumps(c[:60])} {ECO}/{repo} 2>/dev/null | head -1",
                       shell=True, capture_output=True, text=True)
    return bool(r.stdout.strip())


def has_numbers(obj):
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    return bool(re.search(r"\d+(\.\d+)?\s*(%|e-?\d|[eE]rr|误差)?", s)) and len(s) > 8


def judge(level, evidence, repo, audit_mid):
    reasons = []
    for lv in range(min(level, 5), 0, -1):
        need = SCHEME[lv]
        miss = []
        for key in need:
            v = evidence.get(key)
            if v in (None, "", [], {}):
                miss.append(key)
                continue
            if key == "impl_files" and not (files_exist(v, audit_mid) and impl_real(v, audit_mid)):
                miss.append(key + "(占位/缺失)")
            elif key in ("run_artifacts", "tests", "entry", "external_anchor") and not files_exist(
                    [x for x in (v if isinstance(v, list) else [v])], audit_mid):
                if key == "tests" and isinstance(v, list) and len(v) > 0:
                    continue
                miss.append(key + "(工件缺失)")
            elif key == "integration_callers" and not callers_verified(
                    v if isinstance(v, list) else [v], repo):
                miss.append(key + "(grep 无引用)")
            elif key == "benchmark" and not has_numbers(v):
                miss.append(key + "(无数值对照)")
            elif key == "repro_cmd" and not (isinstance(v, str) and len(v) > 5):
                miss.append(key + "(不可复现)")
        if not miss:
            return lv, reasons
        reasons.append(f"L{lv} 缺: {','.join(miss)}")
    return (1 if evidence.get("tests") else 0), reasons


data = json.load(open("/root/tp-agent/work/m29637/verdict_evidence_m29637.json"))
gl, why = judge(data["maturity_level"], data["evidence"], data["repo"], data["mission_id"])
print("claimed:", data["maturity_level"], "-> gate_level:", gl)
print("why:", why)
print("DISPOSITION:", "confirmed" if gl >= 2 else "REOPENED")
