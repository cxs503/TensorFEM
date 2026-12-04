# 用两种脊线方向的三角网格复核钢板承载上界

三块四边简支 DH36 板均采用 20 mm 厚度、374.2 MPa 屈服应力和小挠度 Johansen 准则，塑性弯矩为 37420 N。角点约束，板中心承受均布矩形压力。先用解析虚功在横向与纵向脊线间选择较低的运动学上界，再将所选的脊线和斑载边缘嵌入三角网格，在 74、444、2664 个三角形上分别优化所有内部节点挠度。

独立复核时从每个三角形的三个节点重新拟合平面。相邻平面的梯度跳量模乘以铰长、再乘塑性弯矩，即为该铰的内功。在载荷斑内对线性挠度沿条带积分得到单位压力外功，两者相除为表中复核上界。静力下界取自单独认证的弯矩场。

| 板 / 斑尺寸 (m) | 脊线轴 | 解析上界 (MPa) | 最细网格虚功比 (MPa) | 静力下界 (MPa) | 剩余区间占比 |
|---|---|---:|---:|---:|---:|
| 1.5 × 1 / 0.375 × 0.5 | y | 2.371800 | 2.371800 | 2.298532 | 3.0891% |
| 2.5 × 1 / 0.625 × 0.5 | x | 1.893796 | 1.893796 | 1.667751 | 11.9361% |
| 0.75 × 2.4 / 0.375 × 0.6 | y | 3.169279 | 3.169279 | 2.358740 | 25.5749% |

九组网格中，单位外功的最大绝对误差为 6.66e-16，从节点重建的虚功比与线性规划目标的最大差为 0.000979 Pa。三块板在这些网格上得到的上界与解析机制相近；剩余区间仍限制了对极限压力的判定精度。

## 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_stretched_ridge_mesh.py "$d/dh36-target-redistribution.json" >/tmp/plate-mesh.json
diff -u "$d/dh36-target-ridge-mesh.json" /tmp/plate-mesh.json
python -m pytest -q tests/test_plate_mechanism_lp_bound.py tests/test_plate_patch_plastic_bounds.py
```

[九组网格及逐项误差](assets/gap_pp3_von_karman/dh36-target-ridge-mesh.json) · [静力下界](DH36-TARGET-REDISTRIBUTION.md)
