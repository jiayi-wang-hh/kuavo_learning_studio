# Normal / Recovery VLA 离线 Action Agreement

## 当前状态（2026-11-10）

分析程序已实现；三套 Recovery 数据预检、真实数据 loader smoke test、四套归一化 round-trip 和指标测试已完成。
**完整离线测试已完成。** 结果位于 `outputs/action_agreement_full`，运行日志为 `outputs/action_agreement/full_run.log`。multi / right / front 共 110 条轨迹，每条取 11 个时刻，每个时刻 1 个种子，共 1,210 个配对时刻、2,420 次模型推理。两边均保存完整 `[N, 50, 16]` 物理动作，并完成输入 hash、状态、GT、种子和位置的一致性检查。

首次 CUDA 检测失败是执行沙箱未暴露 `/dev/nvidia*`，不是主机驱动故障；沙箱外 GPU 1 上的实际推理已成功。早期 smoke 未形成可用的完整三类配对，以下结论只依据完整测试；完整测试仅有 1 个种子，不能估计随机采样变异。

| Recovery | Episodes | Frames | FPS | 每条长度 |
| --- | ---: | ---: | ---: | --- |
| multi | 30 | 4250 | 10 | 117–192 |
| right | 30 | 3364 | 10 | 80–135 |
| front | 50 | 9063 | 10 | 124–265 |

路径配置来自当前 `configs/server/lingbot_package_skills.yaml`，Prompt 来自 `configs/deploy/lingbot_skill_demo.yaml`。运行时保存解析后的完整配置及 norm/config SHA256。四套 checkpoint 均为 50-step chunk：Normal 66480，multi 39750，right 50000，front 39620。使用 Recovery 数据，无需加载 Normal 的训练数据（该 checkpoint 中保留的是旧训练路径）。现有 metadata 只标记训练集，结果属于训练分布诊断，不能声称验证集泛化。

## 运行

从仓库根目录，用已有 lingbotvla 环境。默认读取本地数据，无机器人、ROS、RPC、Skill Switching 或 Blending 调用。

```bash
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_action_agreement.py --stage preflight

# GPU 驱动可用后先运行一条 episode；CUDA_VISIBLE_DEVICES 选择空闲 GPU。
CUDA_VISIBLE_DEVICES=1 /home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_action_agreement.py \
  --stage run --episodes 0 --points 11 --repeats 3 \
  --output outputs/action_agreement_smoke

# 三类、全部 110 条轨迹，每条 21 个采样位置，每个位置 3 个种子。
CUDA_VISIBLE_DEVICES=1 /home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_action_agreement.py \
  --stage run --output outputs/action_agreement_full

# 对已保存的预测重算指标/图表，不加载模型。
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_action_agreement.py \
  --stage analyze --output outputs/action_agreement_full

/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m unittest kuavo_server.tools.test_offline_action_agreement -v
```

`run` 每类数据依次启动 Normal / Recovery 子进程，使模型退出后释放显存。每次只加载一套模型。可以使用 `--stage predict --skills multi --policy normal` 或 `--policy recovery` 单独重跑，配对参数必须相同。默认输出到 `outputs/action_agreement`。数据集缓存使用 `/tmp/action_agreement_hf`，避免写入原始数据或只读用户 cache。

## 物理空间和配对

复用 Lingbot `deploy/lingbot_vla_policy.py` 的模型加载、图像预处理、infer 和 `FeatureTransform.unapply`。`use_length` 显式设为 checkpoint 的完整 chunk_size，不使用部署的 25-step 执行长度。不另做反归一化，避免重复转换。

Kuavo 原始顺序为 `[left_arm(7), left_gripper, right_arm(7), right_gripper]`，双臂为绝对关节目标（rad），夹爪为 0..1 命令。训练的 `action.arm.position` 是相对当前状态的目标，`unapply` 用各模型 norm stats 反归一化并加回状态，再还原 16D 顺序。四套 stats 的实际 round-trip 最大绝对误差均小于 4e-7，结果见 `normalization_validation.json`。

同一采样位置分别重读同一数据，输入三个原始相机图像和同一状态；保存图像/状态组合 SHA256，并在分析前检查两边 hash、episode、frame、seed、state、GT、有效长度和 progress 完全一致。两个 Prompt 各自设置到原生接口实际读取的 `task` 字段。GT 不传入推理接口，由原生实现构造零 action 占位；不会向模型泄露未来真实动作。

固定每个位置的种子并使用多次独立采样，保存同策略重复间 MAE，辅助判断跨策略差异是否只是 flow sampling 随机性。相同 seed 是配对噪声控制，不意味着两个独立模型的内部随机过程等价。

## 指标和图表

- 全 50 steps 的 Normal–Recovery MAE / RMSE，分别统计左臂、右臂、双臂、夹爪；不将 rad 和夹爪单位混成一个总分。同时保存短期（默认 5 steps，即 0.5 秒）MAE。
- 两模型各自相对 GT 的 MAE / RMSE；尾部只计算真实存在的未来帧，绝不把重复 padding 当 GT。
- 短期方向：未来前 k 步目标相对当前状态的平均位移向量 cosine；k 在轨迹尾部取真实可用步数。分别比较两模型及各自与 GT 的方向。它不是绝对关节姿态的 cosine，也不是单独的瞬时速度。
- 短期目标位移 RMS、逐步路径 RMS、双方静止标记、夹爪二值一致率（0.5 阈值）。臂的静止/方向阈值默认 0.01 rad，可用 `--motion-epsilon` 调整；夹爪采用同数值的命令单位，只供诊断，非校准阈值。
- 任何一方平均位移接近零时，方向 cosine 记为 NaN；双方静止只记录静止，不能作为有效方向一致证据。低模型间误差必须同时检查 GT 误差及三者动作量。
- 进度采用 `frame / (episode_length - 1)`，**只是时间比例**。未提供成功完成事件标注，因此不能将 90% 或结尾直接当作技能切换边界。

输出：

| 文件 | 内容 |
| --- | --- |
| `preflight.json` | checkpoint、Prompt、stats/config hash、数据规模与 CUDA 状态 |
| `{skill}_gt_inventory.csv/.png` | 当前已生成的 GT 短期动作量与时间进度 |
| `{skill}_{normal,recovery}.npz` | 推理后生成：完整物理预测、GT、状态、位置、种子、输入 hash |
| `{skill}_{normal,recovery}_manifest.json` | 推理参数、Prompt、checkpoint、stats 和机器人配置 hash |
| `{skill}_metrics.csv` | 每个采样位置/种子的全部指标 |
| `{skill}_repeat_variability.csv` | 同一策略不同种子的 chunk MAE 基线 |
| `{skill}_progress_bins.csv` | 10 个进度区间，先在 episode 内聚合再跨 episode 平均及标准差 |
| `{skill}_agreement.png` | 动作差异、GT 误差、短期方向与静止诊断 |
| `{skill}_chunks.png` | 第一条被评估轨迹的起/中/末三个完整 16D chunk 对比 |

不能仅凭平均差异下降确认可无缝切换：还需看每条 episode、活动手臂、短期方向、GT 合理性和随机性；完整 50 步在当前采样率对应 5 秒，两策略长远目标不同也会造成差异。第一阶段仅输出离线证据，不产生切换门控或实机安全结论。

## 验证范围

5 项解析型指标测试覆盖静止 NaN、双方静止但 GT 在动、反向运动、夹爪分组、尾部 padding 排除和非有限值拒绝。分析 CSV/PNG 管线用临时目录中的明确合成数据单独验证，不混入实验结果。完整运行已验证四套模型加载、GPU 推理、物理动作还原、同帧配对、CSV 与 PNG 生成；本次全量结果每个时刻只采样一次，重复随机性的基线尚未完成。


## 完整测试结论

**观察到部分接近，但不支持单靠完整双臂 Action Chunk 相似性判定无缝切换。**

以下早期为实际时间比例 ≤20%，后期为 ≥80%；先在 episode 内求均值再跨 episode 平均。MAE 是各关节、各预测步的平均绝对差（rad），不是关节误差的最大值或安全容差。

| Recovery | 完整50步 MAE：早期→后期 | 前5步 MAE：早期→后期 | 后期完整差异低于早期的轨迹 |
| --- | --- | --- | --- |
| multi | 0.3386 → 0.2060（下降39.2%） | 0.0682 → 0.0522 | 30 / 30 |
| right | 0.1766 → 0.1442（下降18.3%） | 0.0348 → 0.0397 | 19 / 30 |
| front | 0.2749 → 0.2210（下降19.6%） | 0.0473 → 0.0428 | 39 / 50 |

- multi 的左臂完整差异从 0.2995 降至 0.0878，但右臂后期仍为 0.3242。总体下降不等于双臂都一致。
- right 的实际 Recovery 手臂是右臂，其完整差异从 0.2345 增至 0.2524；总体下降主要来自左臂。前5步双臂差异也略增，不能据此认为执行手臂趋于一致。
- front 的双臂完整差异在约60–70%时间附近最低（对应进度 bin 约0.132 rad），末段反弹至约0.235 rad。左臂接近的同时，右臂开始分歧；不是越到结尾越一致。
- 后期短期方向 cosine（排除不足5帧的尾部点）分别为 multi 0.163、right 0.247、front 0.698，front 比另外两类更接近，但尚非普遍方向一致。
- 后期夹爪完整 chunk 的二值一致率分别为 multi 78.5%、right 73.5%、front 91.2%；right 从早期87.1%下降，不能由双臂平均分掩盖夹爪分歧。

### GT 和静止检查

所有1,210个采样点均未触发“双臂双方同时静止”（默认短期位移 RMS ≤0.01 rad）的标记。后期且真实未来不少于5步的点，GT 短期位移 RMS 为0.037 / 0.037 / 0.058 rad，因此当前下降并不是“两边都不动”造成的。

为避免轨迹尾部有效 GT 越来越短带来虚假的误差下降，下表只保留后期且存在完整5步真实 GT 的点，对齐同一0.5秒支持范围：

| Recovery | Normal 对 GT 前5步 MAE | Recovery 对 GT 前5步 MAE |
| --- | ---: | ---: |
| multi | 0.0524 | 0.0021 |
| right | 0.0401 | 0.0016 |
| front | 0.0378 | 0.0028 |

Recovery 在这些训练轨迹上贴近真实动作；Normal 偏离 Recovery 示范，可能反映任务目标不同或恢复场景下的分布差异，不能仅凭这种偏离断言 Normal 在正常任务上不合理。轨迹结尾缺少完整未来50步，完整 chunk 的长期分歧无法由完整 GT 进一步检验。

当前支持继续研究按活动手臂、短窗口、夹爪和场景状态联合判断的可行性；尚不支持直接设一个统一50步双臂相似度阈值用于切换。时间进度不是成功完成标注，本次也是训练集单种子诊断；没有运行机器人、实际切换或 Action Blending。

汇总：`results_summary.csv`、`results_summary.json`、`agreement_overview.png`；每类详细图为 `{skill}_agreement.png`，完整16维chunk示例为 `{skill}_chunks.png`。`summarize_results.py` 可在结果目录中重建汇总。
