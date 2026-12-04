# 让塑性铰网格同时贴合屋脊和载荷斑边界，钢板承载上界会怎样变化？

四边简支的 20 mm DH36 钢板屈服应力为 374.2 MPa。采用 Johansen 塑性弯矩和小挠度机制，分别考察两个局部载荷斑和两个全板载荷工况。每个工况都从其解析屋脊长度出发；均布载荷正方形还可和精确压力 24mₚ/a² 核对。

以矩形载荷的四条边所在直线分割原有屋脊三角形，相邻片共用交点，将分出的凸多边形三角化。新边允许沿载荷边界产生斜率跳跃。模型保留原来的屋脊位移场，再对新网格整体细分两次，在每个网格上重新求解塑性铰虚功最小的分片线性位移。

按三角形的垂向切片独立积分外功，检查单位载荷虚功归一化，并从节点位移独立重算二面角核对铰功。表中以已认证的静力下界和本次最细网格的运动学上界计算剩余区间占上界的百分比。

| 板 / 载荷斑 (m) | 解析屋脊上界 (MPa) | 贴合载荷边界后 0 / 1 / 2 次加密 (MPa) | 静力下界 (MPa) | 区间宽度 (%) |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 2.048945 | 2.048945 / 2.048945 / 2.048945 | 1.959638 | 4.3586 |
| 2 × 1 / 2 × 1 | 0.529146 | 0.529146 / 0.529146 / 0.529146 | 0.523880 | 0.9952 |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 / 0.898080 / 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 1.902763 | 1.902763 / 1.902763 / 1.902763 | 1.877051 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_ridge_fitted_mesh.py docs/assets/gap_pp3_von_karman/dh36-ridge-patch-bounds.json --fit-patch-edges --check-against docs/assets/gap_pp3_von_karman/dh36-patch-fitted-ridge.json
```

[网格层级与独立做功数据](assets/gap_pp3_von_karman/dh36-patch-fitted-ridge.json) · [解析屋脊](DH36-RIDGE-PATCH-BOUND.md) · [认证静力下界](DH36-ENRICHED-POTENTIAL-CORES.md)
