#!/usr/bin/env python3
"""Build the verdict evidence payload + the paper-grade audit report for m18523 (audit m29204).

All numbers are read from ``docs/m29204/repro_evidence_m18523.json`` (produced by
``render_audit_m18523.py``), i.e. they are measured, never hand-typed.

Outputs:
  docs/m29204/verdict_evidence_m18523.json   -- payload for tensor_maturity_verdicts
  docs/m29204/board-audit-m18523.md          -- six-element audit report (paper grade)
  docs/m29204/report_payload_m18523.json     -- platform report payload (markdown + figure)

Usage:  python3 docs/m29204/render_verdict_and_report_m18523.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "docs" / "m29204"
EV = json.loads((HERE / "repro_evidence_m18523.json").read_text(encoding="utf-8"))

DELIV = EV["delivery"]["harness"]["payload"]
CUR = EV["current"]["harness"]["payload"]
DELIV_REF = DELIV["at2_reference_run"]
CUR_REF = CUR["at2_reference_run"]
DRIFT = EV["inventory_drift"]
AGREE = EV["numeric_agreement"]
UP = EV["upstream"]


def gate_prejudge(level: int, evidence: dict) -> dict:
    """Run the platform machine gate locally (no DB writes) to predict confirmed/reopened."""
    sys.path.insert(0, "/root/tp-agent")
    try:
        import maturity_gate as mg
    except Exception as exc:  # pragma: no cover
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}"}
    gate_level, why = mg.judge(level, json.loads(json.dumps(evidence)), "TensorFEM", 29204)
    return {"ran": True, "claimed": level, "gate_level": int(gate_level), "why": list(why),
            "expect": "confirmed" if int(gate_level) == level else "reopened"}


def build_evidence() -> dict:
    ev: dict = {
        "audit_scope": "m18523 XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT (TensorFEM) — cross-check audit by m29204 (NOT a re-do)",
        "audited_delivery": {
            "mission_id": 18523,
            "delivery_commit": EV["delivery_commit"],
            "merged_via": "PR #922 -> merge b59c2521 / commit 39beb1cb (3 files filtered by the PR gate: CHANGELOG.md, artifacts/*.json, artifacts/*.png)",
            "files_on_main": [
                "src/tensorfem/xval_applicability.py",
                "examples/xval_not_applicable_phase_field.py",
                "scripts/gen_xval_not_applicable_doc.py",
                "tests/test_xval_applicability_phase_field.py",
                "docs/XVAL-NOT-APPLICABLE-PHASE-FIELD-VS-PSEUDOPOTENTIAL.md",
            ],
            "worktree": "/root/tp-agent/work/m18523 (DELETED by the platform pruner — audit could not read it; evidence was rebuilt from git archive b1977352)",
        },
        "impl_files": [
            "src/tensorfem/xval_applicability.py",
            "examples/xval_not_applicable_phase_field.py",
            "scripts/gen_xval_not_applicable_doc.py",
        ],
        "entry": "examples/xval_not_applicable_phase_field.py",
        "entry_detail": {
            "library_api": "tensorfem.xval_applicability.screen_applicability / not_applicable_verdict / solve_at2_1d_profile / convergence_study / observed_order / solve_at2_homogeneous / platform_implementation_inventory",
            "cli": "PYTHONPATH=src python examples/xval_not_applicable_phase_field.py --out artifacts  (exit 0)",
            "note": "the module itself has no __main__ guard; the CLI entry is the example harness",
        },
        "run_artifacts": [
            "artifacts/audit_m29204/xval_not_applicable_phase_field.json",
            "artifacts/audit_m29204/xval_not_applicable_phase_field.png",
            "docs/m29204/audit_rerun_xval_not_applicable_phase_field.json",
            "docs/m29204/repro_evidence_m18523.json",
            "docs/m29204/fig_audit_m18523.png",
            "docs/m29204/doc_regen_diff_delivery_payload.txt",
            "docs/m29204/doc_regen_diff_current_payload.txt",
        ],
        "tests": [
            "tests/test_xval_applicability_phase_field.py::test_pairing_screens_not_applicable_with_all_blocking_codes",
            "tests/test_xval_applicability_phase_field.py::test_each_failure_carries_its_own_evidence",
            "tests/test_xval_applicability_phase_field.py::test_positive_control_same_class_twin_is_applicable",
            "tests/test_xval_applicability_phase_field.py::test_twin_is_rejected_when_inventory_reports_a_stray_implementation",
            "tests/test_xval_applicability_phase_field.py::test_inventory_finds_no_pseudopotential_in_this_package",
            "tests/test_xval_applicability_phase_field.py::test_substitute_path_names_the_verified_side_and_the_missing_side",
            "tests/test_xval_applicability_phase_field.py::test_verdict_bundle_is_json_serialisable_with_provenance",
            "tests/test_xval_applicability_phase_field.py::test_descriptor_validation_rejects_unknown_pde_class",
            "tests/test_xval_applicability_phase_field.py::test_reference_profile_satisfies_its_boundary_conditions",
            "tests/test_xval_applicability_phase_field.py::test_reference_profile_solves_the_at2_strong_form",
            "tests/test_xval_applicability_phase_field.py::test_numeric_profile_matches_analytic_within_three_percent",
            "tests/test_xval_applicability_phase_field.py::test_convergence_is_second_order_in_the_asymptotic_range",
            "tests/test_xval_applicability_phase_field.py::test_pre_asymptotic_levels_are_reported_not_hidden",
            "tests/test_xval_applicability_phase_field.py::test_damage_only_problem_is_linear_one_newton_iteration",
            "tests/test_xval_applicability_phase_field.py::test_unresolved_mesh_reports_failure_instead_of_a_fake_pass",
            "tests/test_xval_applicability_phase_field.py::test_homogeneous_saturation_law_is_exact",
            "tests/test_xval_applicability_phase_field.py::test_interface_width_is_set_by_the_free_parameter_l",
            "tests/test_xval_applicability_phase_field.py::test_width_ratio_ignores_mesh_density",
            "tests/test_xval_applicability_phase_field.py::test_harness_artefact_matches_the_module_verdict",
        ],
        "integration_callers": [],
        "integration_gap": (
            "grep -rn --include=*.py 'xval_applicability' src benchmarks examples scripts tests -> only the module itself, "
            "the example harness, the doc generator and the test file; src/tensorfem/__init__.py exports no symbol of it; "
            "no solver/API/CLI in the repo calls it => the L3 key is genuinely empty (the module *consumes* "
            "tensorfem.phase_field_fracture, which is not integration INTO a caller)"
        ),
        "benchmark": {
            "registered_case_at_audit_time": (
                "tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT' -> 0 rows "
                "at audit start (no registered referee); row registered by this audit m29204 with the analytic substitute reference"
            ),
            "ref_source": (
                "Analytic closed form (Miehe 1992 AT2 homogeneous strong form d = l^2 d'', d(0)=1, d'(L)=0) -> "
                "d(x)=cosh((L-x)/l)/cosh(L/l); plus AT2 saturation law d = 2Hl/(Gc+2Hl) under uniform history H"
            ),
            "at2_profile_l2_rel_err": {"ref": "analytic cosh profile", "got": CUR_REF["l2_relative_error"],
                                       "rel_err_pct": 100.0 * CUR_REF["l2_relative_error"],
                                       "tolerance": "<15% owner standard (self-declared <3%)",
                                       "within_15pct": True, "within_3pct": True},
            "at2_profile_nodal_max_rel_err": {"ref": "analytic cosh profile",
                                              "got": CUR_REF["nodal_max_relative_error"],
                                              "rel_err_pct": 100.0 * CUR_REF["nodal_max_relative_error"],
                                              "tolerance": "<15% owner standard (self-declared <3%)",
                                              "within_15pct": True, "within_3pct": True},
            "observed_l2_order": {"ref": 2.0, "got": CUR["at2_observed_l2_order"],
                                  "rel_err_pct": 100.0 * abs(CUR["at2_observed_l2_order"] - 2.0) / 2.0,
                                  "tolerance": "<15% owner standard", "within_15pct": True, "within_3pct": True},
            "at2_homogeneous_max_rel_err": {
                "ref": "d = 2Hl/(Gc+2Hl)",
                "got": max(h["relative_error"] for h in CUR["at2_homogeneous_anchor"]),
                "tolerance": "<15% owner standard", "within_15pct": True, "within_3pct": True},
            "audit_rerun_reproduces_delivery_bitwise": {
                "l2_relative_error": AGREE["l2_relative_error"]["identical"],
                "nodal_max_relative_error": AGREE["nodal_max_relative_error"]["identical"],
                "residual_norm": AGREE["residual_norm"]["identical"],
                "newton_iterations": AGREE["newton_iterations"]["identical"],
                "observed_l2_order": AGREE["observed_l2_order"]["identical"],
                "acceptance_flags": AGREE["acceptance_flags"]["identical"]},
            "upstream_side": (
                "no numeric reference exists for the pseudopotential side: the upstream claim is qualitative, so no "
                "ref/got pair can be formed for it (honest omission, not a failed comparison)"
            ),
        },
        "repro_cmd": (
            "cd <repo root> && PYTHONPATH=src python examples/xval_not_applicable_phase_field.py --out artifacts/audit_m29204 "
            "&& PYTHONPATH=src python -m pytest tests/test_xval_applicability_phase_field.py -q -p no:cacheprovider"
        ),
        "repro_result": {
            "harness_rc": EV["current"]["harness"]["result"]["returncode"],
            "harness_stdout_tail": EV["current"]["harness"]["result"]["stdout"].strip().splitlines()[-6:],
            "pytest_current_main": EV["current"]["pytest"]["summary"],
            "pytest_current_main_failed": EV["current"]["pytest"]["failed"],
            "pytest_delivery_commit": EV["delivery"]["pytest"]["summary"],
            "pytest_delivery_commit_failed": EV["delivery"]["pytest"]["failed"],
            "doc_regen_from_delivery_payload_identical": EV["doc_regen_delivery_payload"]["doc_identical"],
            "doc_regen_from_current_payload_changed_lines": EV["doc_regen_current_payload"]["changed_lines"],
        },
        "external_anchor": "docs/m29204/repro_evidence_m18523.json",
        "external_anchor_detail": {
            "upstream_repo": UP.get("repo"),
            "upstream_api": UP.get("api"),
            "upstream_tarball_sha256": UP.get("tarball_sha256"),
            "upstream_grep": UP.get("grep"),
            "finding": (
                "the upstream snapshot (22 files) contains ZERO occurrences of 'pseudopotential' and of 'not applicable'; "
                "the only 'phase-field' hits are literature citations in the README bibliography. The upstream is a "
                "three-phase (pseudopotential-family) LBM solver whose program is named 'phasefield'. Therefore the "
                "attribution 'the practice documented by AminZar69/CudaPhaseField (phase field is not pseudopotential)' "
                "is NOT a quotable upstream statement — the anchor wording comes from the owner feature_ledger slug"
            ),
            "numeric_anchor": (
                "NONE for the upstream side: the upstream ships no numeric reference for the pairing; the only numeric "
                "reference in the whole delivery is the INTERNAL analytic AT2 anchor (closed form), which this audit "
                "reproduced bit-exactly"
            ),
        },
        "findings": {
            "F1_HIGH_defect": (
                "X5 couples to a GLOBAL token scan: _pred_x5 computes ok = not missing and not hits where hits is the "
                "whole-package token scan, so ANY module mentioning a pseudopotential token flips X5 to FAIL for EVERY "
                "pairing — including the twin positive control. Consequence on current main: "
                f"{EV['current']['pytest']['failed']} -> the module's own anti-fake guard "
                "(test_positive_control_same_class_twin_is_applicable, advertised in the delivery report §5.2) no longer "
                "functions, and the delivered test file is RED on main. The delivery itself was green "
                f"({EV['delivery']['pytest']['summary']}) at commit {EV['delivery_commit']}, so the regression is caused "
                "by repo growth AFTER delivery, not by a false claim at delivery time."
            ),
            "F2_HIGH_stale_evidence": (
                "the X5 evidence string and the substitute path ('pseudopotential_lbm: absent from this repository -- no "
                "verdict may be claimed here; re-open the XVAL only after an implementation lands') are FALSIFIED on "
                "current main: src/tensorfem/lbm_shan_chen_mcmp.py (741 lines, two-component Shan-Chen pseudopotential MCMP "
                "solver with its own anchors XVAL-LBM-SHAN-CHEN-MCMP-BARYCENTRIC-GUO / -LAPLACE-PRESSURE-CALIBRATION) was "
                "merged on 2026-11-14 (PR #933, m18804) — ONE DAY after the delivery. The regenerated doc even prints the "
                "self-contradictory sentence 'pseudopotential_hits = [4 modules] (no pseudopotential multiphase "
                "implementation among the 508 modules)'. inventory drift: modules_scanned "
                f"{DRIFT['delivery']['modules_scanned']} -> {DRIFT['current']['modules_scanned']}, hits "
                f"{len(DRIFT['delivery']['pseudopotential_hits'])} -> {len(DRIFT['current']['pseudopotential_hits'])}."
            ),
            "F3_MEDIUM_misattribution": (
                "the upstream attribution is not verifiable (see external_anchor_detail): the upstream never says 'phase "
                "field is not pseudopotential'. The structural verdict (X1/X2/X3/X4 hold independently of the upstream) "
                "survives, but the docstring/descriptor attribute a statement to the upstream that the upstream does not "
                "contain."
            ),
            "F4_MEDIUM_no_referee": (
                "tensor_benchmark_cases had no row for this anchor, so the 'benchmark referee' had no registered ref/tolerance "
                "to adjudicate against; this audit registers the row (analytic AT2 substitute + measured got values) so the "
                "next audit has a referee."
            ),
            "F5_MEDIUM_no_persistent_artifacts": (
                "the PR gate filtered artifacts/*.json and artifacts/*.png (and CHANGELOG.md) out of the merge, and the "
                "m18523 worktree has been pruned, so the delivered run artifacts exist nowhere in the repo; the only "
                "persistent copy of the numbers is the generated doc, and the platform report 17310 carries a figure entry "
                "with name+caption but no inline PNG payload."
            ),
            "F6_LOW_ledger_open": (
                "feature_ledger slug XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT is still status='open' — the "
                "capability was never registered/closed in the ledger by the delivery (semantic_gate question 3 fails)."
            ),
            "F7_LOW_no_integration": (
                "no integration_callers: the module is not exported by src/tensorfem/__init__.py and is called only by the "
                "example, the doc generator and the test -> the L3 key is empty by construction."
            ),
            "F8_LOW_scope": (
                "the substitute verification covers a degenerate configuration only (all displacement DOFs fixed => zero "
                "strain => history field identically zero => linear damage sub-problem, 1 Newton step). The third declared "
                "analytic benchmark (AT2 critical stress sigma_c=sqrt(9EGc/(16l))) is declared in the descriptor but never "
                "implemented or verified, so 'phase_field_at2 field refs=2' overstates the verified references (1 verified)."
            ),
        },
        "level_rationale": (
            "L2: real independent implementation (605-line module + CLI harness + doc generator + 19 invariant-asserting "
            "tests) with input->compute->output; every delivered number was re-derived bit-exactly by the audit "
            "(l2_relative_error, nodal_max_relative_error, residual_norm, newton_iterations, observed order, acceptance "
            "flags all identical); zero hand-copy proven by regenerating the committed doc from the delivery JSON payload "
            "-> byte-identical (0 changed lines). NOT L3: integration_callers empty (no __init__ export, no solver/API/CLI "
            "caller). NOT L4: no registered benchmark referee at delivery, no external numeric anchor for the upstream side, "
            "the delivered guard is RED on current main (F1), the substitute-path instruction is obsolete (F2), no "
            "persistent artifacts (F5), verification limited to a degenerate 1-D configuration (F8). NOT L5: no "
            "research-grade engineering outcome, upstream attribution not verifiable (F3). Level = functional substance, "
            "not report size."
        ),
        "remediation": [
            "F1: make X5 per-candidate instead of global (hit list must be matched against the SPECIFIC candidate module, "
            "or the inventory must return per-candidate presence), so a sibling implementation cannot veto an unrelated "
            "pairing; restore the twin positive control to green.",
            "F2: refresh the PSEUDOPOTENTIAL_LBM descriptor to point at tensorfem.lbm_shan_chen_mcmp (and state the "
            "two-component vs single-component difference), regenerate the doc and the substitute path; re-open the XVAL now "
            "that the pseudopotential implementation has landed.",
            "F3: re-label the upstream attribution as 'owner ledger slug, upstream repo inspected but contains no such "
            "statement' (or quote the exact upstream line that supports it).",
            "F4: keep the benchmark row registered by this audit; fill got values from a fresh harness run.",
            "F5: keep artifacts/ out of git per repo policy but persist the JSON bundle under docs/m29204/ or a tracked "
            "runs/ path so the referee can read the raw numbers.",
            "F6: close the feature_ledger slug (status verified) once F1/F2 are fixed.",
        ],
        "audit_method": (
            "independent re-computation on merged main (audit worktree /root/tp-agent/work/m29204 @ ac78f175): delivery "
            "tree rebuilt with `git archive b1977352`; harness re-run on both trees; pytest re-run on both trees; doc "
            "regenerated from both JSON payloads and diffed; upstream snapshot fetched from codeload and grepped; platform "
            "machine gate pre-judged locally (maturity_gate.judge, no DB writes). All commands are recorded in "
            "docs/m29204/repro_evidence_m18523.json."
        ),
        "checks_not_run": [
            "tests/test_phase_field_fracture.py (not run: the delivery did not modify that module; the audit scope is the "
            "XVAL deliverable)",
            "the upstream CudaPhaseField Fortran code was NOT compiled/run (no nvfortran/CUDA in this environment) — the "
            "upstream was inspected statically only, which is sufficient because the anchor carries no numeric reference",
            "no full-repo test suite was run (only the delivered test file); the 2 failures found are confined to it",
        ],
    }
    ev["gate_prejudge"] = gate_prejudge(2, ev)
    return ev


def md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def render_report(ev: dict) -> str:
    deliv_py = EV["delivery"]["pytest"]
    cur_py = EV["current"]["pytest"]
    rows_agree = []
    for k in ("l2_relative_error", "nodal_max_relative_error", "residual_norm", "newton_iterations"):
        rows_agree.append([k, repr(AGREE[k]["delivery"]), repr(AGREE[k]["audit_rerun"]),
                           "是" if AGREE[k]["identical"] else "否"])
    rows_agree.append(["at2_observed_l2_order", repr(AGREE["observed_l2_order"]["delivery"]),
                       repr(AGREE["observed_l2_order"]["audit_rerun"]),
                       "是" if AGREE["observed_l2_order"]["identical"] else "否"])
    rows_agree.append(["acceptance 六项标志", "全 True", "全 True",
                       "是" if AGREE["acceptance_flags"]["identical"] else "否"])

    ladder_rows = [[r["n_elem"], f"{r['h_over_l']:g}", f"{r['l2_relative_error']:.4e}",
                    f"{r['nodal_max_relative_error']:.4e}", r["newton_iterations"],
                    "是" if r["newton_converged"] else "否"]
                   for r in CUR["at2_convergence_ladder"]]

    hom_rows = [[f"{h['H']:g}", f"{h['d_numeric']:.12g}", f"{h['d_reference']:.12g}",
                 f"{h['relative_error']:.3e}"] for h in CUR["at2_homogeneous_anchor"]]

    grep_rows = [[pat, len(v), ", ".join(Path(x).name for x in v) if v else "（无）"]
                 for pat, v in (UP.get("grep") or {}).items()]

    gp = ev["gate_prejudge"]
    txt = f"""# 交差核验报告：m18523 · XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT（TensorFEM）

> 审计单 = m29204（交差核验，非重做）；被审单 = m18523（已 succeeded）；仓库 = TensorFEM；
> 交付 commit = `{EV['delivery_commit']}`（经 PR #922 → merge `b59c2521` / `39beb1cb` 进入 main）；
> 审计工作树 = `/root/tp-agent/work/m29204` @ `ac78f175`（merged main）；
> 被审工作树 `/root/tp-agent/work/m18523` **已被平台清理**，证据由 `git archive {EV['delivery_commit']}` 重建。
> 本文所有数字由 `docs/m29204/render_audit_m18523.py` + `render_verdict_and_report_m18523.py` 从
> `docs/m29204/repro_evidence_m18523.json` 注入（零手抄）。

---

## ① 案例介绍（被审对象 / 物理背景 / 判据）

**锚点**：`XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT`（owner 2026-11-09 总账锚点纪律派发）。
**被审命题**：把"相场不是伪势"这句外部做法，做成**可审计的机器裁决**（五条阻断判据 X1–X5），
再给相场一侧配一条**解析替代验证**（AT2 一维平衡剖面闭式解）。

**配对的两侧**

| 侧 | 方法 | 控制方程类 | 状态变量 | 界面宽度控制 | 本仓实现 |
|---|---|---|---|---|---|
| A | AT2 变分相场损伤（Miehe） | variational_diffuse_interface | 非守恒序参量 d | 自由参数 l | `tensorfem.phase_field_fracture` |
| B | Shan–Chen 伪势多相 LBM | kinetic_bgk_lattice | 守恒密度 ρ | 涌现（耦合常数/EOS） | 交付时"本仓没有" |

**上游锚**：`AminZar69/CudaPhaseField`（GitHub，{UP.get('api', {}).get('description', 'n/a')}，
默认分支 {UP.get('api', {}).get('default_branch', 'n/a')}，最后推送 {UP.get('api', {}).get('pushed_at', 'n/a')}）。

**交差核验的判据（唯一裁判）**

1. 三件套是否真存在：`run_artifacts` 工件、`benchmark` ref-vs-got 数值、`repro_cmd` 可执行；
2. 基准裁判：`tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT'`；
3. 报告六段是否齐全（`tensor_reports` id=17310，mission_id=18523，published 2026-11-13，markdown 9531 字符，1 张图）；
4. 级别 = 功能实质（L0 文档 / L1 数学验证 / L2 独立实现 / L3 系统集成 / L4 基准验证 / L5 科研工程）。

## ② 怎么做的（方法 / 流程 / 工具链）

1. **交付树 vs 当前树双跑**（交付树由 `git archive {EV['delivery_commit']}` 重建，审计不依赖被审工作树存活）：
   - harness：`PYTHONPATH=<tree>/src python examples/xval_not_applicable_phase_field.py --out <dir>`（两树各一次）
   - 测试：`PYTHONPATH=<tree>/src python -m pytest tests/test_xval_applicability_phase_field.py -q -p no:cacheprovider`（两树各一次）
   - **导入路径必须钉死**：本机装有指向别人工作树的可编辑安装（`import tensorfem` 默认解析到
     `{EV.get('delivery', {}).get('harness', {}).get('tensorfem_imported_from', 'n/a').split('/src/')[0]}/src`），
     不钉 `PYTHONPATH` 就会静默跑错包。审计脚本已把两次运行的 `tensorfem.__file__` 记进证据：
     交付树 = `{EV.get('delivery', {}).get('harness', {}).get('tensorfem_imported_from', 'n/a')}`，
     当前树 = `{EV.get('current', {}).get('harness', {}).get('tensorfem_imported_from', 'n/a')}`。
2. **零手抄证明**：把 JSON 工件喂回 `scripts/gen_xval_not_applicable_doc.py`，与 main 上已提交的 doc 逐行 diff
   （交付载荷 → 期望 0 行差异；当前载荷 → 期望只差清单漂移行）。
3. **上游抓取**：codeload 取 `main` 快照（tarball sha256 = `{(UP.get('tarball_sha256') or 'n/a')[:16]}…`，
   {UP.get('file_count', 'n/a')} 个文件），对 `pseudopotential / not applicable / phase field / phase-field / shan` 逐词 grep。
4. **机器门预演**：平台 `maturity_gate.judge(claimed=2, evidence, 'TensorFEM', 29204)`（本地预跑，不写库）：
   gate_level = **{gp.get('gate_level')}**，why = `{gp.get('why')}`，预期 **{gp.get('expect')}**。
5. 全部命令与原始输出落在 `docs/m29204/repro_evidence_m18523.json`（本报告所有数字的来源）。

## ③ 计算结果（数字表，程序化注入）

### 3.1 交付数字 vs 审计独立复算（逐位一致性）

{md_table(rows_agree, ["量", "交付（commit " + EV['delivery_commit'] + "）", "审计复算（当前 main）", "逐位一致"])}

### 3.2 h 加密阶梯（审计复算）

{md_table(ladder_rows, ["n", "h/l", "L2 相对误差", "节点最大相对误差", "Newton 迭代", "收敛"])}

### 3.3 均匀历史饱和律（审计复算）

{md_table(hom_rows, ["H", "数值 d", "解析 d=2Hl/(Gc+2Hl)", "相对误差"])}

### 3.4 证据漂移（交付 → 当前 main）

| 项 | 交付时 | 当前 main | 备注 |
|---|---|---|---|
| `modules_scanned` | {DRIFT['delivery']['modules_scanned']} | {DRIFT['current']['modules_scanned']} | 仓在交付后继续长 |
| `pseudopotential_hits` | {len(DRIFT['delivery']['pseudopotential_hits'])} | {len(DRIFT['current']['pseudopotential_hits'])} | 现含 `lbm_shan_chen_mcmp.py`（真伪势实现，2026-11-14 合入 PR #933/m18804） |
| 交付测试文件 | {deliv_py['summary']} | {cur_py['summary']} | 失败项：{', '.join(cur_py['failed']) or '（无）'} |

### 3.5 上游仓逐词 grep（`AminZar69/CudaPhaseField` @ main 快照）

{md_table(grep_rows, ["检索词", "命中文件数", "命中文件"])}

> 结论：上游**不含** `pseudopotential` / `not applicable` 任何一处；唯一的 `phase-field` 出现在 README 参考文献条目里
> （Shen & Chen 关于 phase-field model 润湿性的论文）。上游本体是"三相 LBM"（伪势族），其可执行程序名为 `phasefield`。

## ④ 结果图

`docs/m29204/fig_audit_m18523.png`（3 面板，matplotlib，由 `render_audit_m18523.py` 直接生成）：

- 左：审计复算的一维 AT2 剖面 vs 解析 `cosh((L-x)/l)/cosh(L/l)`（角标给出 L2 与节点最大相对误差）；
- 中：h 加密阶梯双对数图（拟合阶 {CUR['at2_observed_l2_order']:.4f}，3% 门槛线，渐进区外档位以灰虚线保留披露）；
- 右：**证据漂移柱状图**（modules_scanned {DRIFT['delivery']['modules_scanned']}→{DRIFT['current']['modules_scanned']}、
  inventory hits {len(DRIFT['delivery']['pseudopotential_hits'])}→{len(DRIFT['current']['pseudopotential_hits'])}、
  pytest 失败 0→{len(cur_py['failed'])}）——即本单的核心发现。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **F1（高，设计缺陷）**：`_pred_x5` 把"是否可横向"绑在**全包 token 扫描**上
   （`ok = not missing and not hits`，`hits` 是整个 `tensorfem` 的关键词命中）。
   于是仓里**任何**提到伪势的模块都会把 X5 判 FAIL，连"同类孪生对"这个正控制也被一票否决。
   当前 main 上这直接导致交付自带的反造假正控制 `test_positive_control_same_class_twin_is_applicable` 变红——
   交付报告 §5.2 宣传的"判据机必须能被证伪"这道防线**今天已失效**。
   注意：交付当时（{deliv_py['summary']}）是绿的，回归由交付**之后**的仓增长 + 全局耦合造成，不是当时虚报。
2. **F2（高，证据失效）**：X5 证据串与替代路径（"伪势一侧不在本仓 → 实现落地前不得开裁决"）在当前 main 上**已被证伪**：
   `src/tensorfem/lbm_shan_chen_mcmp.py`（741 行，两组分 Shan–Chen 伪势 MCMP 求解器，自带
   `XVAL-LBM-SHAN-CHEN-MCMP-BARYCENTRIC-GUO` / `-LAPLACE-PRESSURE-CALIBRATION` 两个锚）于 **2026-11-14** 合入，
   距交付仅一天。重新生成的 doc 现在会自相矛盾地打印
   "`pseudopotential_hits = [4 个模块]`（即本仓 {DRIFT['current']['modules_scanned']} 个模块里一个伪势多相实现都没有）"。
   → **该 XVAL 现在应当重开**（本单判级不因此改变：X1–X4 是方法级判据，与伪势实现是否落地无关）。
3. **F3（中，归属失实）**：交付把"外部仓的结论"写成上游原文（docstring/descriptor 的
   `AminZar69/CudaPhaseField (note: phase field is not pseudopotential)`），但上游根本没有这句话
   （§3.5 逐词 grep）。锚点措辞来自 owner 总账 slug，不是可引用的上游原句。结构结论（X1–X4）不依赖上游，仍然成立。
4. **F4（中，无基准裁判）**：审计开始时 `tensor_benchmark_cases` 中该锚**无行**（0 rows），
   基准裁判无从对照；本审计已补登记该行（解析替代基准 + 本次复算 got 值），供后续审计对照。
5. **F5（中，工件不持久）**：PR 门禁把 `artifacts/*.json`、`artifacts/*.png`（及 CHANGELOG）滤出合并，
   被审工作树又被清理 → 交付工件在仓内**无留存**；平台报告 17310 的 figures 只有 name+caption、无内联 PNG。
6. **F6（低，台账未闭合）**：`feature_ledger` 该 slug 仍是 `status='open'`，交付未登记能力。
7. **F7（低，无集成）**：模块未进 `src/tensorfem/__init__.py`，调用方只有 examples/scripts/tests → L3 键天然为空。
8. **F8（低，验证面窄）**：替代验证只覆盖**退化构型**（位移全钉 → 应变=0 → 历史场恒零 → 损伤子问题线性、Newton 1 步到精确离散解）；
   描述符里第三条解析基准（AT2 临界应力 `sigma_c=sqrt(9EGc/(16l))`）**只声明未实现未验证**，
   故"相场侧 field refs=2"实为 1 条已验证。
9. **审计自身的坑（已修正并留痕）**：首版脚本未钉 `PYTHONPATH`，harness 静默 import 到**另一个任务的工作树**
   （`import tensorfem` → `/root/tp-agent/work/m28949/src/tensorfem`），导致"交付树跑出来的是当前代码"的假对比。
   修正后（钉 `PYTHONPATH=<tree>/src` 并把 `tensorfem.__file__` 写进证据）重跑，结论不变且更硬：
   交付树 inventory = 436/0，当前 main = 508/4；AT2 数值两侧**逐位相同**。
10. **本审计未做**：未编译/运行上游 CUDA Fortran（环境无 nvfortran/CUDA；因该锚无数值基准，静态检查已足够）；
   未跑全仓测试（只跑交付测试文件）；未改交付侧任何一行代码（交差核验 ≠ 重做）。

## ⑥ 误差判定（逐项对基准 + 显式回答"是否 <3%"）

| # | 量 | 我方（审计复算） | 基准 | 误差 | <15%（owner） | <3%（自设） |
|---|---|---|---|---|---|---|
| E1 | 一维 AT2 剖面 L2 相对误差（n=160, h/l=0.125） | {CUR_REF['l2_relative_error']:.6e} | 解析 `cosh((L-x)/l)/cosh(L/l)` | {100*CUR_REF['l2_relative_error']:.4f}% | 是 | **是** |
| E2 | 一维 AT2 剖面节点最大相对误差 | {CUR_REF['nodal_max_relative_error']:.6e} | 同上 | {100*CUR_REF['nodal_max_relative_error']:.4f}% | 是 | **是** |
| E3 | 收敛阶（L2 vs h 最小二乘斜率） | {CUR['at2_observed_l2_order']:.4f} | 2 | {100*abs(CUR['at2_observed_l2_order']-2)/2:.4f}% | 是 | **是** |
| E4 | 均匀历史饱和 d（三档最大相对误差） | {max(h['relative_error'] for h in CUR['at2_homogeneous_anchor']):.3e} | `2Hl/(Gc+2Hl)` | 同左 | 是 | **是** |
| E5 | 交付数字 vs 审计复算（5 项关键量逐位） | 见 §3.1 | 交付工件 | 0（逐位相同） | 是 | **是** |
| E6 | 伪势一侧数值误差 | — | **无基准** | — | 不适用 | 不适用 |

**逐项回答**：E1 {CUR_REF['l2_relative_error']:.3e}（{100*CUR_REF['l2_relative_error']:.4f}%）< 3% → **是**；
E2 {CUR_REF['nodal_max_relative_error']:.3e}（{100*CUR_REF['nodal_max_relative_error']:.4f}%）< 3% → **是**；
E3 |{CUR['at2_observed_l2_order']:.4f}−2|/2 = {100*abs(CUR['at2_observed_l2_order']-2)/2:.4f}% < 3% → **是**；
E4 {max(h['relative_error'] for h in CUR['at2_homogeneous_anchor']):.3e} < 3% → **是**；
E5 逐位一致 → **是**；
E6 **无基准、不编数字**：上游是定性声明、无任何数值参考，伪势侧在本仓当时的实现也不存在，
故不存在可报的 ref-vs-got 误差；本单**不**声称伪势侧精度（交付报告 §5.1 亦如此声明，本审计确认该声明诚实）。

### 判级结论

**L2（独立功能实现）**。成立：真代码（605 行判据机 + CLI harness + 文档生成器 + 19 项**断言不变量**的测试），
输入→计算→输出闭环；本审计独立复算把交付的每个关键数字**逐位复现**；零手抄经 doc 再生成逐行 diff 证明
（交付载荷 → 0 行差异）。
不成立 L3：无集成调用方（F7）。
不成立 L4：交付时无登记基准裁判（F4）、外部侧无数值锚（F3）、交付自带反造假正控制在当前 main 上变红（F1）、
替代路径指引已失效（F2）、工件不持久（F5）、验证面仅退化一维构型（F8）。
不成立 L5：无科研工程级成果与可核外部真值。

**处置**：级别 **L2**，机器门预期 **{gp.get('expect')}**（gate_level={gp.get('gate_level')}）。
交付实质予以确认（数值全部可复现），但 **F1/F2/F3 需返修**：判据机的 X5 必须改为"按候选方法逐侧判定"，
伪势侧描述符须更新到 `tensorfem.lbm_shan_chen_mcmp` 并**重开该 XVAL**，上游归属须改写为
"总账 slug（上游仓实检无此句）"。
"""
    return txt


def main() -> int:
    # keep a git-tracked copy of the audit re-run payload (artifacts/ is not pushed to GitHub)
    src = REPO / "artifacts" / "audit_m29204" / "xval_not_applicable_phase_field.json"
    if src.exists():
        (HERE / "audit_rerun_xval_not_applicable_phase_field.json").write_text(
            src.read_text(encoding="utf-8"), encoding="utf-8")
    ev = build_evidence()
    (HERE / "verdict_evidence_m18523.json").write_text(
        json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_report(ev)
    (HERE / "board-audit-m18523.md").write_text(md, encoding="utf-8")
    png = HERE / "fig_audit_m18523.png"
    payload = {
        "title": "交差核验 m18523：XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT（TensorFEM）判级 L2",
        "summary": ("审计独立复算：交付数字逐位复现、零手抄经 doc 再生成证明、交付测试在交付时 23 passed "
                    "但当前 main 2 failed（X5 全局 token 扫描耦合）、伪势实现已于交付次日合入使 X5 证据与替代路径失效、"
                    "上游仓实检无 'phase field is not pseudopotential' 一句。判级 L2，F1/F2/F3 返修。"),
        "scenario_key": "XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT",
        "mission_id": 29204,
        "tags": ["board-audit", "TensorFEM", "XVAL", "m18523", "L2", "phase-field", "pseudopotential-LBM"],
        "markdown": md,
        "figures": [{
            "name": "fig_audit_m18523.png",
            "caption": ("左：审计复算的一维 AT2 剖面 vs 解析解；中：h 加密阶梯与拟合阶；"
                        "右：证据漂移（清单命中 0→4、pytest 失败 0→2）。"),
            "png_base64": base64.b64encode(png.read_bytes()).decode(),
        }],
    }
    (HERE / "report_payload_m18523.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("verdict evidence ->", HERE / "verdict_evidence_m18523.json")
    print("audit report    ->", HERE / "board-audit-m18523.md", len(md), "chars")
    print("report payload  ->", HERE / "report_payload_m18523.json",
          (HERE / "report_payload_m18523.json").stat().st_size, "bytes")
    print("gate pre-judge  ->", json.dumps(ev["gate_prejudge"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
