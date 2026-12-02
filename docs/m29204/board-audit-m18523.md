# 交差核验报告：m18523 · XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT（TensorFEM）

> 审计单 = m29204（交差核验，非重做）；被审单 = m18523（已 succeeded）；仓库 = TensorFEM；
> 交付 commit = `b1977352`（经 PR #922 → merge `b59c2521` / `39beb1cb` 进入 main）；
> 审计工作树 = `/root/tp-agent/work/m29204` @ `ac78f175`（merged main）；
> 被审工作树 `/root/tp-agent/work/m18523` **已被平台清理**，证据由 `git archive b1977352` 重建。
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

**上游锚**：`AminZar69/CudaPhaseField`（GitHub，Three-Phase Lattice Boltzmann Method  Solver Parallelised with CUDA Fortran，
默认分支 main，最后推送 2026-08-16T18:28:47Z）。

**交差核验的判据（唯一裁判）**

1. 三件套是否真存在：`run_artifacts` 工件、`benchmark` ref-vs-got 数值、`repro_cmd` 可执行；
2. 基准裁判：`tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT'`；
3. 报告六段是否齐全（`tensor_reports` id=17310，mission_id=18523，published 2026-11-13，markdown 9531 字符，1 张图）；
4. 级别 = 功能实质（L0 文档 / L1 数学验证 / L2 独立实现 / L3 系统集成 / L4 基准验证 / L5 科研工程）。

## ② 怎么做的（方法 / 流程 / 工具链）

1. **交付树 vs 当前树双跑**（交付树由 `git archive b1977352` 重建，审计不依赖被审工作树存活）：
   - harness：`PYTHONPATH=<tree>/src python examples/xval_not_applicable_phase_field.py --out <dir>`（两树各一次）
   - 测试：`PYTHONPATH=<tree>/src python -m pytest tests/test_xval_applicability_phase_field.py -q -p no:cacheprovider`（两树各一次）
   - **导入路径必须钉死**：本机装有指向别人工作树的可编辑安装（`import tensorfem` 默认解析到
     `/tmp/tmpf9i7412y/delivery/src`），
     不钉 `PYTHONPATH` 就会静默跑错包。审计脚本已把两次运行的 `tensorfem.__file__` 记进证据：
     交付树 = `/tmp/tmpf9i7412y/delivery/src/tensorfem/__init__.py`，
     当前树 = `/root/tp-agent/work/m29204/src/tensorfem/__init__.py`。
2. **零手抄证明**：把 JSON 工件喂回 `scripts/gen_xval_not_applicable_doc.py`，与 main 上已提交的 doc 逐行 diff
   （交付载荷 → 期望 0 行差异；当前载荷 → 期望只差清单漂移行）。
3. **上游抓取**：codeload 取 `main` 快照（tarball sha256 = `fe70511c087e37b5…`，
   22 个文件），对 `pseudopotential / not applicable / phase field / phase-field / shan` 逐词 grep。
4. **机器门预演**：平台 `maturity_gate.judge(claimed=2, evidence, 'TensorFEM', 29204)`（本地预跑，不写库）：
   gate_level = **2**，why = `[]`，预期 **confirmed**。
5. 全部命令与原始输出落在 `docs/m29204/repro_evidence_m18523.json`（本报告所有数字的来源）。

## ③ 计算结果（数字表，程序化注入）

### 3.1 交付数字 vs 审计独立复算（逐位一致性）

| 量 | 交付（commit b1977352） | 审计复算（当前 main） | 逐位一致 |
|---|---|---|---|
| l2_relative_error | 0.00045974298829308985 | 0.00045974298829308985 | 是 |
| nodal_max_relative_error | 0.012959061012598964 | 0.012959061012598964 | 是 |
| residual_norm | 1.1831396171416535e-19 | 1.1831396171416535e-19 | 是 |
| newton_iterations | 1 | 1 | 是 |
| at2_observed_l2_order | 1.9644238576183835 | 1.9644238576183835 | 是 |
| acceptance 六项标志 | 全 True | 全 True | 是 |

### 3.2 h 加密阶梯（审计复算）

| n | h/l | L2 相对误差 | 节点最大相对误差 | Newton 迭代 | 收敛 |
|---|---|---|---|---|---|
| 5 | 4 | 3.5918e-02 | 2.9092e+03 | 8 | 否 |
| 10 | 2 | 9.0147e-02 | 9.9823e-01 | 1 | 是 |
| 20 | 1 | 2.7242e-02 | 6.0912e-01 | 1 | 是 |
| 40 | 0.5 | 7.2139e-03 | 1.9295e-01 | 1 | 是 |
| 80 | 0.25 | 1.8317e-03 | 5.1100e-02 | 1 | 是 |
| 160 | 0.125 | 4.5974e-04 | 1.2959e-02 | 1 | 是 |

### 3.3 均匀历史饱和律（审计复算）

| H | 数值 d | 解析 d=2Hl/(Gc+2Hl) | 相对误差 |
|---|---|---|---|
| 0.5 | 0.047619047619 | 0.047619047619 | 0.000e+00 |
| 2 | 0.166666666667 | 0.166666666667 | 1.665e-16 |
| 10 | 0.5 | 0.5 | 0.000e+00 |

### 3.4 证据漂移（交付 → 当前 main）

| 项 | 交付时 | 当前 main | 备注 |
|---|---|---|---|
| `modules_scanned` | 436 | 508 | 仓在交付后继续长 |
| `pseudopotential_hits` | 0 | 4 | 现含 `lbm_shan_chen_mcmp.py`（真伪势实现，2026-11-14 合入 PR #933/m18804） |
| 交付测试文件 | 23 passed, 1 warning in 13.28s | 2 failed, 21 passed, 1 warning in 13.99s | 失败项：tests/test_xval_applicability_phase_field.py::test_positive_control_same_class_twin_is_applicable, tests/test_xval_applicability_phase_field.py::test_inventory_finds_no_pseudopotential_in_this_package |

### 3.5 上游仓逐词 grep（`AminZar69/CudaPhaseField` @ main 快照）

| 检索词 | 命中文件数 | 命中文件 |
|---|---|---|
| pseudopotential | 0 | （无） |
| not applicable | 0 | （无） |
| phase field | 0 | （无） |
| phase-field | 1 | README.md |
| shan | 1 | gpu_benchmark.png |

> 结论：上游**不含** `pseudopotential` / `not applicable` 任何一处；唯一的 `phase-field` 出现在 README 参考文献条目里
> （Shen & Chen 关于 phase-field model 润湿性的论文）。上游本体是"三相 LBM"（伪势族），其可执行程序名为 `phasefield`。

## ④ 结果图

`docs/m29204/fig_audit_m18523.png`（3 面板，matplotlib，由 `render_audit_m18523.py` 直接生成）：

- 左：审计复算的一维 AT2 剖面 vs 解析 `cosh((L-x)/l)/cosh(L/l)`（角标给出 L2 与节点最大相对误差）；
- 中：h 加密阶梯双对数图（拟合阶 1.9644，3% 门槛线，渐进区外档位以灰虚线保留披露）；
- 右：**证据漂移柱状图**（modules_scanned 436→508、
  inventory hits 0→4、
  pytest 失败 0→2）——即本单的核心发现。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **F1（高，设计缺陷）**：`_pred_x5` 把"是否可横向"绑在**全包 token 扫描**上
   （`ok = not missing and not hits`，`hits` 是整个 `tensorfem` 的关键词命中）。
   于是仓里**任何**提到伪势的模块都会把 X5 判 FAIL，连"同类孪生对"这个正控制也被一票否决。
   当前 main 上这直接导致交付自带的反造假正控制 `test_positive_control_same_class_twin_is_applicable` 变红——
   交付报告 §5.2 宣传的"判据机必须能被证伪"这道防线**今天已失效**。
   注意：交付当时（23 passed, 1 warning in 13.28s）是绿的，回归由交付**之后**的仓增长 + 全局耦合造成，不是当时虚报。
2. **F2（高，证据失效）**：X5 证据串与替代路径（"伪势一侧不在本仓 → 实现落地前不得开裁决"）在当前 main 上**已被证伪**：
   `src/tensorfem/lbm_shan_chen_mcmp.py`（741 行，两组分 Shan–Chen 伪势 MCMP 求解器，自带
   `XVAL-LBM-SHAN-CHEN-MCMP-BARYCENTRIC-GUO` / `-LAPLACE-PRESSURE-CALIBRATION` 两个锚）于 **2026-11-14** 合入，
   距交付仅一天。重新生成的 doc 现在会自相矛盾地打印
   "`pseudopotential_hits = [4 个模块]`（即本仓 508 个模块里一个伪势多相实现都没有）"。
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
| E1 | 一维 AT2 剖面 L2 相对误差（n=160, h/l=0.125） | 4.597430e-04 | 解析 `cosh((L-x)/l)/cosh(L/l)` | 0.0460% | 是 | **是** |
| E2 | 一维 AT2 剖面节点最大相对误差 | 1.295906e-02 | 同上 | 1.2959% | 是 | **是** |
| E3 | 收敛阶（L2 vs h 最小二乘斜率） | 1.9644 | 2 | 1.7788% | 是 | **是** |
| E4 | 均匀历史饱和 d（三档最大相对误差） | 1.665e-16 | `2Hl/(Gc+2Hl)` | 同左 | 是 | **是** |
| E5 | 交付数字 vs 审计复算（5 项关键量逐位） | 见 §3.1 | 交付工件 | 0（逐位相同） | 是 | **是** |
| E6 | 伪势一侧数值误差 | — | **无基准** | — | 不适用 | 不适用 |

**逐项回答**：E1 4.597e-04（0.0460%）< 3% → **是**；
E2 1.296e-02（1.2959%）< 3% → **是**；
E3 |1.9644−2|/2 = 1.7788% < 3% → **是**；
E4 1.665e-16 < 3% → **是**；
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

**处置**：级别 **L2**，机器门预期 **confirmed**（gate_level=2）。
交付实质予以确认（数值全部可复现），但 **F1/F2/F3 需返修**：判据机的 X5 必须改为"按候选方法逐侧判定"，
伪势侧描述符须更新到 `tensorfem.lbm_shan_chen_mcmp` 并**重开该 XVAL**，上游归属须改写为
"总账 slug（上游仓实检无此句）"。
