# P0-C　真场首动作与联合规划的配对比较

[控制器实现](../pde_wm/wave10_risk_control.py)支持新臂 `fieldpulse_zero_4`。调用方在新的作业分配中显式加入该名称即可。原 v3 的 `plans()`、`config()`、作业顺序和既有收据保持原样。旧归档中的故障标签保留当时的口径，不能依据新代码追溯改写。

## 控制条件

| 名称 | 当前状态 | 候选与未来命令 |
| --- | --- | --- |
| `fieldpulse_zero_4` | 当前真场的 POD 投影 | 连续盒约束首动作，窗口其余动作固定为零 |
| `fieldjoint_zero_4` | 同上 | 窗口内动作联合优化 |
| `field_zero_4` | 同上 | 在零与 C 提案的四个尺度中选首动作，窗口其余动作固定为零 |

前两臂复用同一 [LQPlan.joint](../pde_wm/wave10_risk_planning.py)，共同使用已识别的仿射动力学、逐分量 0.3 限幅、零终端和作业指定的投影迭代数。窗口长度为剩余期数与 4 的较小者。每期只执行首动作并用本臂新场重新规划，所以单脉冲臂也可以在多期连续行动。相同输入且只剩一期时两者目标和决策空间完全相同。已独立演进的闭环末期可能处于不同状态。

两臂具有真场观测特权，仅用当前 64×64 场的 POD 投影进入规划器，不向控制器提供后续真实扰动或真实后继。真实后继半均方场能量及动作均方的 0.01 倍按期计费。两臂每期均调用一次规划器，决策维数不同。报告时分开列出迭代数、`gap`、`residual` 与 `elapsed[arm]`，相同迭代数无法保证相同时延。整批 `elapsed["observe"]` 含共同计算的读出和诊断开销。

## 故障归属

批处理仍会为各臂计算本轨传感器与读出历史。连续真场两臂不使用读出的估计、方向、历史或候选。新记录中下列三项均为 CPU 布尔张量，维度依次为时间、方法、起点。

| 字段 | 定义 |
| --- | --- |
| `bypass_bad` | 连续真场臂中未用的传感器值、估计、方向或监测记忆出现非有限值 |
| `bypass_latent` | 同一旁路的坏值或估计、方向、监测记忆的绝对值超过 100 |
| `field_bad` | 真场臂当前实际使用的场或其 POD 投影有非有限值，含真场菜单 |

两项旁路标志在其他臂恒为假。连续真场臂 `latent` 恒为假，`bad` 严格等于 `field_bad | solve_bad | ~isfinite(cost)`。真场或求解失败时执行零占位并保留故障。物理报警、零参考报警及无效分母继续独立核算。真场菜单需要 C 给出的候选，因此 C 的异常仍记入该臂的 `bad` 和 `latent`。传感器臂沿用原判定。旁路异常需单列，不能纳入连续真场臂的失败率与报警率。

```python
from pde_wm.wave10_risk_summary import first

def side_diagnostics(raw):
    return {
        k: dict(first=first(raw[k].numpy()), any=raw[k].any(0).numpy())
        for k in ("bypass_bad", "bypass_latent", "field_bad")
    }
```

`first` 从第 1 期计数，未出现记为 -1。上述接口适用于新增记录。旧记录缺失字段时不能推定未发生异常。

[测试](../tests/test_wave10_risk_fieldpulse.py)涵盖孤立的 C 估计或方向 NaN、有限记忆超限、传感器缺损、未被传感器采到的场异常、优化失败和非有限真实付费，并核验末期截短、未来零动作与旧清单摘要。

```bash
python -m pytest -q tests/test_wave10_risk_fieldpulse.py tests/test_wave10_risk_control.py
```
