# P0-B　Turb、Jets 的输入与训练流查重

[查重程序](../scripts/check_wave10_risk_overlap.py)在结果开放前比较输入和种子。每项分配只提交一次。共用同一分配的控制器和求解器无需重复提交。共享拟合的多个评估集各提交一行，拟合本身另提交一行。先保留所有相撞记录，不能根据结果决定删去哪一个起点。

## 历史范围

| 可核验的指纹 | Turb | Jets |
| --- | ---: | ---: |
| 早期开发与主实验全部拆分的不同初态 | 46,896 | 40,032 |
| 额外的 320 个 Jets 拟合的初态 | 0 | 337,920 |
| 后续独立评测与旧版 Jets 补录 | 27,136 | 36,456 |
| 原始单精度逐起点合计 | 74,032 | 414,408 |
| 已存双精度紧凑频谱逐起点 | 2,560 | 2,560 |
| 已存整批主评估噪声 | 199 | 551 |
| 完整的教学批次输入与训练流各自数量 | 312 | 2,872 |

汇总基于公开归档。上述紧凑频谱只来自 veto、charge 两个预检。历史单精度原场是 `[1,64,64]`。双精度紧凑频谱由 `wave10_galerkin.project(x[:,0].double())` 产生，单个频谱为 `complex128[43,22]`，去掉均值，仅保留频率上限 21 的半谱。哈希使用 `wave10.common.tensor_id`，包括数据类型、维度和原始字节。两种哈希分别比较，不能用整批哈希推断其中某一个样本没有重复。

索引构建只枚举以下位置，无递归搜寻。

1. [主实验输入摘要](../results/wave10_archive/evidence/input_digests.csv)中的 Turb、Jets 共 74 份，以及 [320 份 Jets 重拟合输入摘要](../results/wave10_archive/evidence/refit_inputs.json)。由指定的 confirm、replica 输入记录和 10 份 Jets 元数据分片提取五类拆分的初态、整批指纹与八个教学批次。逐份核对每个拆分有序初态摘要、拆分内容哈希、评估输入和教师输入构成的完整摘要。若本地存在 `output/review/inputs.zip`，再用其中 `inputs.json`、`refits.json` 交叉核对。只用压缩包里的 JSON，不执行其中代码。
2. 早期开发的两份数据种子 42 和 202709 由 `records/procedures.jsonl.gz` 和 phase 预检的汇总初态补齐。初态只有分任务的集合，缺少逐拆分位置。混合归档分片先按配置前缀筛选，只提取输入字段和教学元数据。不会载入策略输出、轨迹、端点、损失、事件或模型。原始压缩文件含其他字段，扫描时须顺序解压文件字节。
3. phase、return、signed_replay、persistence、veto、charge 的 `preflight.json.gz` 逐一核对完整预检摘要和前序初态集合。旧 Jets 中新增的 1,128 个原始初态单独标记为 `legacy`。复用已有初态的数值求解器和重复执行不增加计数。
4. [原始随机流](../results/wave10_archive/streams/generator_ranges.csv)与[修复后的随机流](../results/wave10_archive/streams/generator_repaired.csv)保留全部 Torch 区间。另补充实际数据集、教师、观察器及后续评估的分配。按整数去重后共有 354,672 个 Torch 种子。该计数跨任务，包含保守筛查用的其他任务 Torch 区间。NumPy 的 reset 标签属于另一套生成器。实际有关性须核对生成器、设备、输入形状与调用顺序。

截至本次构建，394 条归档输入与审查包摘要逐条一致。两份新开发拟合 `preparetrial` 的计划数据种子、拟合标签、教学和 800 次更新的派生区间与上述已列种子未检出相撞。此项仅覆盖分配表。训练完成后的逐样本证据须另查。

## 使用方法

在项目根目录构建基础索引。基础步骤只依赖 Python 标准库。索引和报告均要求新路径，以免误覆盖既有证据。

~~~bash
python scripts/check_wave10_risk_overlap.py --out-index .tmp/risk-history/archive-v1.json.gz
~~~


## 本地核对与交接

17 项测试全部通过，包括用原始数据生成器逐拆分对照随机抽样顺序。基础索引 `archive-v1.json.gz` 为 19,914,140 字节。压缩文件 SHA256 为 `a01ed214b1ba98adda3a7aec5ef7f49ae9c6e5629db68815802e2384d1430363`，规范 JSON 内容摘要为 `73cd46e47d6a3672789375e64b69d4dcc1b5afba40abe9588c3027536bdf78fb`。在没有审查包的机器直接重建原始索引，审查包核对数量会变化。跨机器补全请优先用上述已核对的基础索引。

Windows 上使用 PyTorch 2.7.1 CPU、单线程，未提供历史张量文件，`--replay --risk-dev` 约耗时 8 分 29 秒。已发布的 750 批外力来源均通过整批核对，可提取 Turb 36,736 条、Jets 126,848 条历史驱动的本机表示。750 批噪声全部未能逐字节复现。原场共有 2,343 条不匹配检查，包括 394 份数据集的 1,970 个拆分、4 份开发数据的 20 个汇总成员检查、352 批单独抽样以及一项旧版 Jets 补录。连同噪声共保留 3,093 条异常。这里的单位是指纹检查，不能换算成独立试验或初态相撞次数。原始历史记录依然保留。Windows 重建没有增加已核验的历史噪声逐行指纹或紧凑初态指纹。

上述情况与[既有跨平台抽样诊断](WAVE10_INPUT_REPLAY.md)相符。额外保留的 54 条开发配方每个任务新增 1,262 个本机输入，计数单列。后续新增的 phase、coverage、jump 与重拟合配方尚未列入 `_risk_dev`，须由实际分配表补齐。复核时请在原始生成平台用基础索引再做重建，并保留恢复的字段数量和残余缺口。Windows 复跑索引仅供诊断。

可把基础索引送到原始 Linux 环境，在 CPU 上按已知分配补全。`--bank-root` 是明确给出的历史数据根目录，直接包含 `d<种子>` 子目录。命令中各路径可按部署位置替换。没有对应数据文件时，`--replay` 依照原抽样顺序重建所有必要的随机输入，不执行历史控制或调用模型。只使用 `--bank-root` 则仅投影已提供的历史银行。`--risk-dev` 额外保留本项目开发配方的分配。

~~~bash
HIP_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/check_wave10_risk_overlap.py \
  --index .tmp/risk-history/archive-v1.json.gz \
  --bank-root data/wave10 --bank-root outputs/wave10_precision/data \
  --replay --risk-dev --out-index .tmp/risk-history/worker-v1.json.gz
~~~

补全时，先用 `weights_only=True` 与内存映射从指定数据文件提取各拆分 `u[:,0]`。若文件缺失，则重放短期数据集的随机抽样、扰动、观测、掩码和额外目标抽样，避免重新积分 PDE。按拆分核对原始初态后才记录投影。早期开发按汇总集合核对。直接评估初态、噪声与外力分别重建，整批指纹匹配后才加入逐样本指纹。没有旧逐行真值的派生投影和驱动只代表本机对已核验来源的转换。跨平台差异保留在 `replay_failures`，不会删除原始指纹或用本机不匹配的指纹替代。程序的 `--replay` 与 `--risk-dev` 选项各自只需在基础索引上执行一次。

`--risk-dev` 按注册配方而非运行结果保守预留 smoke、exact、trial、labels、calib、factors、refine、valuelabels、planningtrial、planning、gatetrial、tune、otrial、oracle、modepilot 的 54 条不同分配。在同一环境下按初态种子、噪声种子、起点数、期限合并共享分配。涉及重复的控制器或传感器布置沿用共同的原始抽样。未核验作业实际使用了本机生成的字节，这些记录单独标为 `risk_recipe`。新拟合和新确认输入应由主线程显式传入。若要审查的对象本身就是上述开发配方，应从基础索引开始，避免与自己相撞。

~~~bash
python scripts/check_wave10_risk_overlap.py \
  --index .tmp/risk-history/worker-v1.json.gz \
  --assignments .tmp/risk-history/new-inputs.json \
  --current-bank-root outputs/wave10_risk/data128/data \
  --out-report .tmp/risk-history/overlap-v1.json
~~~

`--current-bank-root` 用于新训练分配的紧凑频谱。缺少这些文件时可省略该项，报告会将训练频谱标为缺口。退出码 2 且已出具报告表示发现相撞，需要复核。退出码 0 只表示所查输入未命中或单独建索引成功。配置错误、证据不一致也会导致非零退出，须同时检查错误和报告。没有完整输入时严禁据此断言独立。

## Python 接口

~~~python
from scripts.check_wave10_risk_overlap import (
    audit, build_history, check_seed_plan, load_history, project_training, verify_evaluation,
)
from pde_wm.wave10_risk_refit import assigned_bank, training_row

history = load_history(".tmp/risk-history/worker-v1.json.gz")
train = training_row(training_root, env, ds, role)
train = project_training(train, [training_root / "data"])
test = assigned_bank(env, initial, noise, n, horizon, allocation_id, role)
verify_evaluation(test, horizon)
report = audit([train, test], history)
~~~

- 也可直接使用 `build_history()`，或 `build_history(replay=True, bank_roots=[...], risk_dev=True)`。报告记录输入列表与索引的规范 JSON 摘要。`check_seed_plan(rows,history)` 接受仅有种子信息的分配表，供抽样前检查。
- 每行必填唯一 `id`、`env` 和 `role`。评估行另填 `initial`、`noise`、`proof`、`noise_rows`、`drive_rows`。`proof` 是 `wave10_veto.inputs` 的第二返回值。逐起点噪声和驱动均用 `tensor_id` 哈希原始 `bank["noise"]` 和 `bank["drive"]` 的每一行，噪声包含最后一个时点。若有随机门控可加 `random`。`verify_evaluation` 在原分配平台核对种子、期限和实际张量哈希。
- 训练行另填 `ds`、`seed`、原样 `holdout.fingerprint` 作为 `fingerprint`、八条按序的 `teaching` 元数据。每条至少包含 `training_seed`、`input_id`、`stream_id`。教学流的整组摘要、各批次输入和各批次训练流分别查重。默认 `updates=800`。若训练前尚无教学流，报告保留缺失项并预查教学种子。
- 一条 `matches` 对应一个匹配字段及其摘要。`new` 和 `history` 给出分配标识、环境、字段或拆分、从零计数的行号。包括同一分配内、跨分配及跨环境的重用。`seed_matches` 记录精确种子区间相交和仅低 32 位相同的区间，后者是保守预警。除基础种子外还检查外力与教学的 +17 偏移、各分片以及观察器每次更新的范围。种子命中应单独解释，不能直接换算成重复试验个数。

## 适用限制

历史边界为上述已知 Wave-10 输入分配和明确列出的附加配方。整条随机流、整条观测噪声及逐初态的精确摘要无法识别任意重叠子串、轻微数值偏移或未知来源。未发布试跑、其他时期的数据、未列出的重训、不同长度噪声前缀、任意派生控制和人工调参接触均无完整证明。完全相同的初态或训练流不应计作新的独立性证据。共享干预设计须按配对结构解释。发现冲突时先保留该分配、位置、作用范围及处理记录，在打开任何新确认结局之前处理。

[测试](../tests/test_wave10_risk_overlap.py)覆盖跨拆分、跨任务和同一行重复，噪声与教学批次单独相撞，种子偏移与区间边界，损坏收据和索引，已知生成器的纯 CPU 抽样重放，单精度来源到双精度投影，以及公开归档计数。

~~~bash
python -m pytest -q tests/test_wave10_risk_overlap.py
~~~
