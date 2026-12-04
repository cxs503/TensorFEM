# 用沿屋脊对角线布置的平衡弯矩模式收紧 DH36 板承载区间

板为四边简支、角点压住的 20 mm DH36 板，屈服应力 374.2 MPa。分析采用小挠度、刚塑性 Johansen 弯曲模型。单位宽度塑性弯矩为 37,420 N。目标是找到在相同载荷下同时满足平衡、支承边界与主弯矩屈服条件的静力场。独立运动学上界来自归档屋脊机制。

在正象限，从载荷斑边界到板角沿屋脊机制的对角线六等分。五个内分点的坐标给出五组张量积位势的半宽。全板受压时采用整条对角线。对称延拓后，每组位势增加一个 Airy 平衡场和一个法向弯矩再分配场。保留原场的缩放自由度，同时释放两个条带压力分量。线性规划先约束六个均布方向，逐次加入违反屈服条件的主方向。每个候选场均按全部 Bernstein 控制张量的最大绝对主弯矩缩放，再以独立的递归细分证书核对载荷。表中保留下界取已有证书和新证书的较大值。


| 板 / 载荷斑 (m) | 原保留下界 (MPa) | 新场认证下界 (MPa) | 更新后保留下界 (MPa) | 运动学上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.959638 | 1.961223 | 1.961223 | 2.048945 | 4.2813% |
| 2 × 1 / 2 × 1 | 0.524836 | 0.525083 | 0.525083 | 0.529146 | 0.7680% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.896355 | 0.898080 | 0.898080 | 0.0000% |
| 2 × 1 / 1 × 0.25 | 1.877051 | 1.877114 | 1.877114 | 1.902763 | 1.3480% |

每个工况用四个正弦试函数独立检验内外虚功，新证书载荷下的最大绝对残差为 3.49e-10 N。均布正方板另有精确界 24mₚ/a²。两次拟合、认证和虚功复算的输出逐字节一致。各组的完整系数、证书和残差可供继续拟合。区间仅适用于这里的小挠度塑限模型。

[场系数、认证压力和虚功残差](assets/gap_pp3_von_karman/dh36-ridge-moment-refit.json) · [固定静力场证书](DH36-FIXED-FIELD-CERTIFICATE.md) · [独立运动学上界](DH36-RIDGE-PATCH-BOUND.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_ridge_moment_refit.py "$d" > /tmp/ridge-refit.json
diff -u "$d/dh36-ridge-moment-refit.json" /tmp/ridge-refit.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[联合拟合全部平衡系数并重建证书](DH36-JOINT-COEFFICIENT-REFIT.md)
