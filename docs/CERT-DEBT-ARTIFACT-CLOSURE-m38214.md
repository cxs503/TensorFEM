# 锚点证书债务收账（m38214，重开 PR#1281 第 2 轮）：fem_thermal / fem_sent_j_integral 图件闭环

原 PR#1281（m21948）于 2026-11-05 被 owner 裁定关闭，本单为「管到底」第 2 轮重开。
功能不变：闭合 `benchmarks/verified/anchor_certificate_debt.json` 中两条 contradicted
锚点的 `E_ARTIFACT_MISSING` 缺陷（证书在、图件丢——`gates_verified.json` 声明的
PNG 工件未入库，审计器判 `E_ARTIFACT_MISSING`，fail-closed 测试拒绝放行）。

## 修复
1. `fem_sent_j_integral`：`run.py --stage assemble` 从已提交缓存
   （ladder/control/plane_strain，零重求解，8.8 s）重建 6 张 PNG；
   代码自原修复提交 46ff83cc 起零改动（`git diff 46ff83cc main -- run.py
   edge_crack_sent.py` 为空），重建字节与原提交逐字节一致
   （56071/31962/52020/32653/44356/43045）。
2. `fem_thermal`：`run.py` 全量重跑（28.6 s）重建 result.json + 4 张 PNG +
   gates_verified.json；重建字节与原提交逐字节一致
   （38493/39069/52187/34748）。
3. `git add` 全部 10 张 PNG（审计器以 `git ls-files` 判跟踪态）。
4. `tools/verified_anchor_audit.py --write` 刷新债务账本与证书总表：
   债务 11→9（shrink-only）；审计器 certified 39→41、contradicted 2→0；
   `--check` 零漂移（unregistered/stale/drift 全空）。

## honest FAIL 保留
`fem_thermal.case_c_convergence_order` 实测阶 0.0（判据 ≥1.0）仍 FAIL：2D 瞬态 Q4
后向 Euler 在 dt∝h² 同步加密下误差平台（5.9e-3 相对 L2 在 4 网格 × 8× 时间步
加密下不变，非求解器离散误差；IC 在 Dirichlet 边不连续 + 双 Fourier 参考截断 80
奇模，二者均与 h/dt 无关）。真实数值欠账，不粉饰，留待后续单。

## 建议新条目（总账）
- slug: `GAP-FEM-CERT-DEBT-REMAINING`
- 标题: 收账剩余 9 个锚点证书债务（全部 E_NO_GATES）
- 量化验收: 债务账本 9→0；`tools/verified_anchor_audit.py` contradicted=0 ∧
  uncertified=0；`tests/test_verified_anchor_certificates.py` 绿
- 所属域: TensorFEM
