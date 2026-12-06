# Historical Buffer Matching / Recovery End-State Normal Prediction

两个实验均已在现有数据上完成，结果目录：`outputs/action_continuation/`。
只修改离线工具与报告；复用模型加载、数据读取、推理、各自 norm stats 和既有只读 prefix observer。未修改 checkpoint、模型源码或机器人控制代码，未构造机器人接口、发送控制指令、切换 Skill 或 Action Blending。

## 用户补充的进度约束

没有明确配对记录，用户确认可寻找未配对 Normal 演示；随后要求从相应 failure 可能发生的 progress 附近找动作。主实验因此使用任务循环锚点，而非两类录像的全局时间百分比：

- multi / front：各循环 `A2=left_place_completed` 前后2秒。
- right：各循环 `A2a=right_pick_for_flip_completed`、`A2b=right_flip_completed`、`A3=right_pick_for_place_completed` 前后2秒。
- 全库匹配另存为 `global_control`，仅作取消阶段限制的对照。不能用它的较好分数冒充符合阶段约束的结果。

阶段选择是当前任务语义下的实验假设，不是 failure 的真实发生时刻。锚点由 `package_normal_anchors_v1_5_named` 提供，标记为自动候选，未人工确认。程序逐条将其状态和时间戳与 Normal 原始数据核对；200条轨迹均通过。`--progress-window` 可修改窗口；各技能中心锚点由离线脚本顶部 `ANCHOR_IDS` 明确列出。改变中心锚点后应重建buffer并重做匹配。

## A：结果

Normal 本地数据路径复用既有 Progress Monitor 提取工具的路径，避免 checkpoint YAML 中不可用的旧 `/root/bayes-tmp/...` 路径：
`/media/data/training_data/task3_package_pick_place_pack_flip_lerobot/lerobot`。

200条 Normal 示范、265,921帧，以10帧为stride构建25,705个完整50步片段，不跨episode、不使用尾部padding。Buffer保存实际状态、单独双臂/夹爪状态、真实物理action chunk、episode/frame、相对时间戳、全局时间比例、循环时间比例、弱阶段、最近任务锚点及有符号时间偏移。任务阶段候选数为multi/front各4,668，right为8,066，覆盖199条Normal轨迹；没有有效锚点邻域的轨迹不会回退到全库混入主实验。

Recovery查询复用第一轮完整测试的预测与真实状态，共287个最后20%时间内的采样点（multi79、right80、front128）。它们来自此前每条11个时刻的采样，并非连续读取最后20%的每一帧。程序核对缓存状态和有效GT与原始Recovery数据一致，保存来源hash与manifest。Normal buffer动作是示范GT，Recovery query动作是其VLA预测；二者均为绝对关节目标（rad）和标称0..1夹爪命令，没有混用模型归一化空间。

分别输出state-only、action-only、joint和joint_gated的top-5候选。state与action各包含关节RMSE、夹爪RMSE；joint是四项标准化距离的RMS，关节尺度0.1rad、夹爪尺度0.2。joint_gated要求四项分别满足阈值，无候选时显式保存matched=False，不强行选择一个“成功匹配”。这些是探索参数，不是物理切换或安全容差。top-k可能为同一轨迹的相邻重叠chunk，不是独立成功样本。

| Skill | 5步有达标候选的查询比例 | 25步 | 50步 | 25步联合最近候选：状态/动作关节RMSE rad |
|---|---:|---:|---:|---:|
| multi | 17.7% | 0% | 0% | 0.150 / 0.153 |
| right | 2.5% | 0% | 0% | 0.156 / 0.183 |
| front | 0% | 0% | 0% | 0.164 / 0.191 |

这不表示完全没有相近片段，而是当前较紧的四项阈值没有筛出25–50步候选。尺度放宽为关节0.2rad、夹爪0.4后，25步有候选的查询比例分别89.9%、65.0%、73.4%，结果对阈值敏感。相反，收紧到0.05rad/0.1时都没有达标候选。

状态最近不等于动作最近：例如multi前25步state-only候选状态RMSE约0.117rad，但动作RMSE约0.250rad；action-only候选动作RMSE改善到约0.135rad，同时状态RMSE升至约0.198rad。联合排序给出折衷，并不能消除真实姿态差异。

另存目标相对各自当前状态的运动差异、方向cos和动作量，避免绝对姿态相近掩盖运动不同或静止退化。

## B：结果

在GPU 1上一次加载Normal，依次读取三类Recovery每条轨迹最后5帧的实际三路相机和实际状态，共550个观测（150/150/250），使用Normal prompt和Normal norm stats，保存完整50步。重点统计前5/10/25步，未把未来Recovery GT送入推理。

| Skill | 前25步左臂目标位移RMS rad | 前25步右臂目标位移RMS rad | 末帧当前过程分类 |
|---|---:|---:|---|
| multi | 0.076 | 0.341 | P2a 8条，P3 22条 |
| right | 0.037 | 0.211 | P3 30条 |
| front | 0.133 | 0.330 | P2a 9条，P3 41条 |

位移统计先在每条轨迹最后5个观测内平均，再跨episode平均。各轨迹末帧实际双夹爪均张开；前25步末预测右夹爪闭合的数量分别11/30、23/30、3/50，左夹爪均保持开。动作上存在“右臂接手”的倾向，并非双方静止，也未普遍退回左手重新抓取。但关节目标本身不是末端运动学或成功抓取证据。

参考Normal片段来自A的末帧25步进度约束joint近邻，选择依据是Recovery预测与实测状态，而不是待测Normal预测，避免用待测预测挑选最有利参考。

| Skill | 末帧Normal前25步与参考MAE rad | 静止hold基线 | Recovery末帧预测基线 |
|---|---:|---:|---:|
| multi | 0.142 | 0.114 | 0.115 |
| right | 0.151 | 0.136 | 0.134 |
| front | 0.155 | 0.149 | 0.155 |

因此Normal的前25步并未在这个未配对参考上稳定优于hold，不足以确认“合理接续”。参考本身也存在姿态、包裹布局和动作时机差异；这个对照不能用于断言Normal一定失败。

只读Monitor来自既有 `vision_unweighted/best.pt`，使用同一推理prefix的特征、每帧输出6类概率，不更改动作。它描述当前图像所处过程，不是预测未来会执行哪个过程，也不判定Recovery成功。Normal训练/Recovery输入分布差异，以及既有PIL/torchvision resize差异均记录在manifest。

关键帧抽查记录另存 `visual_review.md`：front ep0的蓝色包裹位于黄色平台区域；right ep0出现右夹爪约18步闭合、参考Normal却约47步才闭合；multi ep0与近邻Normal ep46/frame1090的包裹在平台上的布局不同。因此动作近邻不能替代视觉场景匹配。

记录尾部仅剩1–5步Recovery GT，不存在完整的后续Normal任务真实动作。GT误差只在真实存在的部分统计；完整50步属于预测分析，没有伪造后续GT。

## 代码与运行

入口：`kuavo_server/tools/offline_skill_continuation.py`。它复用 `offline_action_agreement.py` 中提取的 `load_offline_policy`、`open_offline_dataset`、`offline_observation`，保留原始agreement命令和结果格式。

```bash
# CPU阶段：构建Buffer和匹配；无需GPU权限。
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_skill_continuation.py --stage buffer
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_skill_continuation.py --stage match

# 必须在可见/dev/nvidia*的主机执行环境运行；普通受限沙箱可能看不到GPU。
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  /home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_skill_continuation.py --stage predict-end

# 仅重建CSV/图/报告，不加载模型。
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_server/tools/offline_skill_continuation.py --stage analyze

# 也可以用--stage run依次执行全部阶段。--output选择另一个结果目录。
# --episodes 0限制Recovery查询与B；--normal-episodes 0只用某条Normal示范。
# --no-probe关闭可选的Monitor；--plot-episodes控制代表轨迹的完整动作图数量。
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m unittest \
  kuavo_server.tools.test_offline_action_agreement kuavo_server.tools.test_offline_skill_continuation -v
```

关键产物：

- `report.md`、`visual_review.md`：自动汇总和关键帧抽查。
- `A_overview.png`、`A_matches.csv`、`A_gate_counts.csv`：阶段约束匹配、分项距离、联合近邻、阈值敏感性及全库对照。
- `normal_buffer.npz`、`buffer_manifest.json`：可复用历史Buffer和锚点/数据溯源。
- `A_examples/`：各类3条代表轨迹的Recovery当前图像、对应Normal候选当前及后续图像，以及动作对比。
- `{skill}_end_normal.npz`、`{skill}_B_manifest.json`：全部实际末帧输入关联、完整预测、有效GT、时间戳与Monitor概率。
- `keyframes/`：全部110条轨迹的最后5帧、三路相机contact sheet。
- `chunks/`：各类3条代表轨迹的完整16维动作对比。
- `B_metrics.csv`、`B_summary.csv`、`B_endpoint_summary.csv`、`B_overview.png`：各窗口的动作量、首步偏移、参考误差、方向、夹爪变化。
- `validation.json`：550个输出shape/finite和概率校验；全部110个末帧与原agreement同种子、同输入hash的预测逐值相同（max difference=0），验证helper重构和只读Monitor未改变这些动作。

10项单元测试通过，覆盖episode边界、阶段邻域、锚点错位拒绝、单位与窗口长度、state/action检索冲突、无候选、并列排序及原agreement退化情形。实际CSV、图表和三路视频读取已在真实数据上跑通。
