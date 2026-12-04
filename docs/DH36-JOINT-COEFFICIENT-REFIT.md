# 联合调整已有平衡场的系数，DH36 板的静力下界能否继续提高？

取同一批简支钢板与中央载荷斑。钢板厚 20 mm，屈服应力 374.2 MPa，采用小挠度 Johansen 塑限和已独立核对的屋脊运动学上界。上一次只重新拟合两个条带压力和五组对角线位势，这次从其场系数出发，允许所有压力、位势及再分配系数在同一次求解中变化。

| 板 / 载荷斑 (m) | 先前保留下界 (MPa) | 联合拟合的证书 (MPa) | 新保留下界 (MPa) | 上界 (MPa) | 剩余区间占比 |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.961223 | 1.962708 | 1.962708 | 2.048945 | 4.2088% |
| 2 × 1 / 2 × 1 | 0.525083 | 0.525660 | 0.525660 | 0.529146 | 0.6588% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.897033 | 0.898080 | 0.898080 | 0.0000% |
| 2 × 1 / 1 × 0.25 | 1.877114 | 1.878549 | 1.878549 | 1.902763 | 1.2726% |

将每个系数的增量按它对 Bernstein 控制张量分量的最大贡献归一化，增量限制为 0.05。以种子场接近饱和的主方向初始化线性规划，每次在全板重新计算实际谱半径，再把最多 256 个违反约束的控制点的主方向加入下一次规划。保留所有迭代中实际可行载荷最大的场；至多执行 30 次。当规划压力与已认证可行场足够接近时，允许提前结束。优化步的限制只适用于这次搜索。

候选场先按控制张量的峰值重新缩放，再用独立的递归细分屈服证书核对压力。每个场同时验证四个正弦试位移的内外虚功和既有运动学上界。全板均布的正方板有解析极限 24mₚ/a²；归档分别保留本次新场与所有已知证书中的最优下界。两次独立运行给出相同的 JSON。

[完整系数及虚功残差](assets/gap_pp3_von_karman/dh36-joint-refit.json) · [前一组静力场](DH36-RIDGE-MOMENT-REFIT.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_ridge_moment_refit.py --joint "$d" > /tmp/joint-refit.json
diff -u "$d/dh36-joint-refit.json" /tmp/joint-refit.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[同初值对照：交叉组合位势尺度](DH36-CROSSED-RIDGE-CONTROLS.md)
