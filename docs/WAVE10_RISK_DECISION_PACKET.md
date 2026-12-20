# 两次实际决策的匿名复算

[打包程序](../scripts/build_wave10_decision_packet.py)对已核对过所有尝试的本地结果执行定向导出。与旧版 review-materials.zip 及原始实验目录隔离。没有修改已登记的计算源码。执行目录为仓库根目录，默认输出位于本地 output/review。

```sh
python -B -m scripts.build_wave10_decision_packet
python -B -m pytest -q tests/test_wave10_decision_packet.py
```

当前 decision-evidence.zip 为 3,599,262 字节。SHA-256 为 `e12ad202095afa8789978fa000eb1e439c9d1fcfc981b0dc87e71dbc62e0b1b0`。代码、说明、数值数组、十进制大整数和混合树权重都在包内。去除训练路径、版本定位信息、时间和进程元数据。函数体按源码树选取，另提供独立的入口和输入核查。数字内容足以从指定的来场和提案出发，不包括之前的训练和前缀状态重建。

## 检查层次

在空目录解压。第一条命令从储存的价格系数和误差预算核算 59 次终点来场的所有解与三张表，再独立检查 143 组信息菜单、1,620 个唯一未来和 715 个读取预算的上下界。读取预算按事件展开，不视作独立重复。其后依次从指定来场重复积分两次终期案例、单点菜单、全部案例。默认只用 NumPy，GNU/Linux 可选本地编译包内的整数变换。每个输出目录均为新建。

```sh
python -I -B decisions.py --out quick
python -I -B decisions.py --out from_state --replay example
python -I -B decisions.py --out one_menu --replay star
python -B risk_fixed_fft.py ./checked.so
python -I -B decisions.py --out all_recomputed --kernel ./checked.so --replay all
python -I -B risk_last_plot.py quick figures
```

Windows 与 Linux 各自解压，快速入口均报 19 项摘要通过。两次已选来场及所有数据集的计数一致。Windows 三项单元和集成测试通过，含篡改一行输入、植入未登记文件、非法转角、持时和顶点别名。完整默认复算与旧的 last_history、last_clock、last_bit 三表逐字节相同，715 项确定遗憾、先抽问题和自适应混合界逐值相同。测试不把摘要当作对原始输入真实性的证明。

从原来场重新积分的可选检查独立于上述摘要和价格读取。所有结论均指定于离散来场和候选。跨步累计、提前终止、定点数余量见[终期](WAVE10_RISK_LAST.md)和[询问](WAVE10_RISK_QUERY.md)。Linux 隔离复算在 proof227 目录使用从压缩包编出的内核。Windows 使用另一个目录与纯 NumPy 变换。运行中不据此改写结果。

## 从来场重新积分的关闭核对

2026 年 12 月 21 日 02:29:31 北京时间，Linux 的完整离线复算以状态 0 结束。核对了 19 个文件，重算全部 59 个终点来场及 143 个菜单，包含 1,620 份不同未来、715 个读取预算。按菜单约束需要 0、1、2、3、4 个坐标的次数为 89、4、17、13、20。这个计数限于所给的有限菜单。连续核额外干预的计数见[连续读数](WAVE10_RISK_STAR.md)。

在 Windows 上以纯 NumPy 重新积分图中两次决策。在 Linux 上从同一个 ZIP 编译所配变换内核，并从来场重算全部案例。完整重算和 Windows 快速结果的四份表逐字节一致。这里的起点是给定来场，未复算观测器训练及来场前轨迹。另以本地测试复核 3 项通过。

| 输出 | 数据行 | SHA-256 |
| --- | ---: | --- |
| last_bit.csv | 2 | `0f087d00e794dc3867673c7b0f60b1a3a81dee9af0a14bb7c61137301f241205` |
| last_clock.csv | 59 | `dd6f34ad05ea7f5decaf8c1802f467126818b678b7ad9f82e8f6ec982bca1d36` |
| last_history.csv | 179 | `f5630511d557c4a4b82a016fb1dbfccbe4dcbae323b82545ee793491c939f206` |
| queries.csv | 715 | `e4e2a6f5b9160667ccf075ab1d24cdfabada5c71ea71feb6f9db7d1d1e3ec9e4` |
