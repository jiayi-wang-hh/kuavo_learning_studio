# Bottle Handover：Normal 与 Recovery 示教轨迹重叠分析

2026-11-17。离线读取数据与视频；没有运行 VLA/VLM、ROS 或机器人，没有修改运行脚本、配置、权重和数据集。

## 结论

**有连续相似段，主要是右手持瓶上抬；目前没有证据证明两套示教存在可直接无缝切换的双臂公共轨迹。** Recovery 第二次抓起后的上抬，最像 Normal 第一次抓起后、左手接瓶之前的上抬。Recovery 左臂基本全程停在原处；Normal 左臂逐渐参与交接。瓶子相对右手的夹持位置、倾角也存在差异。

另一个发现：当前固定 Normal 接续目标 **episode 3 / frame 114** 符合“左手刚开始动”，但距离 Recovery 出口较远，不应把它称为两套技能已经对齐的公共姿态。它仍可作为人为指定的 Normal 相位目标，但插值幅度明显大于选择贴近 Recovery 的 Normal 片段。

## 数据与方法

- Normal：`/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot`，51 episodes / 13978 frames，10 Hz。
- Recovery：`/media/data/training_data/task4-a_bottle_handover_failure_lerobot/right_hand_drag_and_pick/lerobot`，30 episodes / 6423 frames，10 Hz。
- 读取所有 episode 的实测 `observation.state` 和夹爪 `action`，不是用动作指令代替实际关节位置。
- 16 维状态：左臂7关节、左夹爪、右臂7关节、右夹爪。关节比较使用14维，两臂分别计算误差；夹爪用于阶段筛选。
- Normal 候选：第一次右夹爪连续3帧满足 command ≥ 0.5、feedback ≥ 0.25 后，到左夹爪开始闭合前；只保留右闭、左开（command/feedback ≤ 0.15）的连续段。共4938帧。
- Recovery 候选：最后一次持续闭合指令之后，右夹爪反馈也满足闭合的连续持瓶段，到 episode 结束。共1912帧。30条都能找到两次持续闭合事件；28条还明确满足 ≤0.15 的中间张手反馈标准，9/10号的中间张手反馈不满足该严格标准。因此这里按“最后抓取阶段”取段，没有把所有示教都强称为满足当前在线两次有效抓取门控。
- 稳定闭合是夹爪状态代理，不构成独立的瓶子接触标注；选出的代表片段进一步查看头部与右腕视频。
- 比较所有 Recovery × Normal episode 组合，检索同为10 Hz的连续2秒/3秒窗口。按两臂14关节的平均平方差选最接近窗口，不允许逐帧乱序匹配。要求双方窗口右手末端净位移均 ≥ 3 cm，避免把完全静止误称为相似运动。
- 另比较 Recovery 最终帧、最后2秒与 Normal 候选，区分“中途有相似段”和“出口可接续”。
- FK 复用仓库 `fk_positions` 和 s49 URDF，坐标为机器人 `base_link` 下末端坐标系原点；**不是瓶子位置、标定后的指尖TCP或离桌高度**。14维关节误差也检查腕关节，但没有单独估计瓶子6D姿态。
- episode/frame 均从0计数，下面时间为各自 episode 内相对时间。

## 连续相似段

比较30条 Recovery 各自在所有51条 Normal 中的最佳2秒窗口：

| 指标 | 中位数 | 含义 |
|---|---:|---|
| 双臂14关节 RMSE | 0.152 rad（约8.7°） | 对应窗口逐帧、逐关节误差 |
| 左臂末端位置 RMS 差 | 6.9 cm | 与关节最优窗口配对后的FK误差 |
| 右臂末端位置 RMS 差 | 8.6 cm | 同上，并非单独最小化位置误差 |
| 右手净运动方向余弦 | 0.941 | 20/30条 > 0.8，支持总体运动方向相似 |

3秒窗口的双臂关节 RMSE 中位数为0.171 rad，右末端位置 RMS 差中位数9.1 cm。因此相似性并非只来自一张相近静态图，但运动幅度、腕姿和绝对位置并不相同。

### 例一：关节距离最小的连续2秒配对

| 数据 | Episode | 帧 | 时间 |
|---|---:|---:|---:|
| Normal | 34 | 100–120 | 10.0–12.0 s |
| Recovery | 18 | 130–150 | 13.0–15.0 s |

双臂关节 RMSE 0.0865 rad；整个窗口最大单关节差0.246 rad。左/右末端位置 RMS 差分别6.65/8.96 cm。右手净运动方向余弦0.985；右手净位移分别15.8/13.3 cm。

头部画面可以看到两者均已持瓶并上抬，左手尚未接瓶；Normal 左手已经开始参与。右腕画面显示瓶子相对手的姿态并非完全相同。

![最接近的连续片段](assets/handover_overlap_20261117/best_continuous_windows.jpg)

![相同片段中间帧的右腕画面](assets/handover_overlap_20261117/best_right_wrist.jpg)

### 例二：按双臂误差排序位于中间的配对

| 数据 | Episode | 帧 | 时间 |
|---|---:|---:|---:|
| Normal | 34 | 98–118 | 9.8–11.8 s |
| Recovery | 16 | 166–186 | 16.6–18.6 s |

双臂关节 RMSE 0.154 rad；左/右末端位置 RMS 差6.31/10.80 cm。方向余弦0.959，但 Recovery 右手净位移25.8 cm，Normal 16.0 cm。恢复轨迹的持瓶姿态也有明显差别。说明方向接近不等于同一条轨迹。

![中间水平的配对](assets/handover_overlap_20261117/median_continuous_windows.jpg)

![中间水平配对右腕画面](assets/handover_overlap_20261117/median_right_wrist.jpg)

30个最佳双臂2秒配对的 Normal 来源集中在 **episode 34（18条）与42（12条）**。这是当前检索得到的相近示例，不代表所有 Normal episode 都具有统一出口窗口。

## 为什么仍不能直接衔接

### 1. 左臂所处阶段不同

Recovery 最后抓取后的片段，左臂各关节最大变化量的中位数仅0.00039 rad，基本静止。Normal 整个抓取到交接前片段的对应中位数为0.838 rad。

只按右臂找最相近 Normal 最终姿态时，左末端差中位数会达到18.3 cm。不能用右手相近来断定双臂都对齐，也不能假设恢复后左手已经处在 Normal 接瓶阶段。

### 2. 中途相似，不等于 Recovery 最终帧相同

按双臂关节距离，为每条 Recovery 最终帧选择最接近的 Normal 交接前帧：

- 双臂关节 RMSE 中位数0.186 rad。
- 右末端位置差中位数11.3 cm，左末端8.6 cm。
- Recovery 最后2秒对齐 Normal 任意2秒，双臂关节 RMSE 中位数0.179 rad，右末端位置 RMS 差10.9 cm。

作为**离线敏感性分析，非线上门限修改**：要求14个关节各自误差 ≤0.15 rad，同时两侧末端各自距离 ≤5 cm，30条 Recovery 中没有一条能在候选段任一帧找到满足这些条件的 Normal 帧。放宽至0.25 rad / 8 cm时，14条在中途能找到，但最终帧仍为0条。放宽至0.35 rad / 12 cm时，最终帧有11条。不能据此宣称直接切换已可靠，也不建议仅为通过而放宽线上安全条件。

### 3. 当前固定 Normal 目标偏远

当前 `handover_normal_early_resume.json` 对应 Normal episode 3 / frame 114（11.4 s），确实是左手刚开始运动的阶段。但比较全部30条 Recovery 最终帧：

- 右末端到该目标距离17.7–30.8 cm，中位数 **24.6 cm**。
- 左末端距离9.6–11.3 cm，中位数11.3 cm。
- 双臂关节 RMSE 中位数0.384 rad，右臂单独0.518 rad。

这里是实测示教末端与固定目标的对比，**不是实际部署插值的误差或日志结果**。最近一次选择的目标满足用户要求的早期相位，但没有优化 Recovery 出口距离；这一点需要明确纠正。

![Recovery末端、相近Normal段与当前固定目标](assets/handover_overlap_20261117/terminal_vs_normal.jpg)

### 4. 相同手臂关节仍不能保证相同瓶子姿态

代表头部/右腕画面显示，瓶子相对手指的位置、倾角不完全相同。Normal 要接瓶，依赖瓶身给左手留出的可抓部位。保持右夹爪闭合、将双臂插值到 Normal 关节目标，只能对齐本体姿态，不能自动消除不同的瓶子夹持偏移。

## 对当前架构的建议（没有实现或修改配置）

1. **保留“右手持瓶上抬 → Normal 左手接瓶”的语义衔接点**。两套数据支持这个方向，无需笼统地判为完全没有相似段。
2. Normal 接续候选优先从与 Recovery 更接近的片段中选，而不是先固定某个“左手刚动”的平均代表帧再要求所有出口都过去。34/42号片段是已找到的候选，仍需评估任务阶段和持瓶几何是否适配。
3. 选择时同时考虑双臂关节、双末端、夹爪及瓶子相对右手姿态，必要时保留一个很短的过渡；不要只匹配右手或头相机画面。
4. 如果要证明 Normal 从候选位置能继续接瓶，需要进一步做离线策略续接评估或受控真机实验；本次纯示教比较没有运行策略，因此不能给出成功率，也没有证明当前 checkpoint 能从该中间状态可靠续接。
5. 在确认上述结果前，本次没有把34/42号目标替换进部署。现有运行保持原配置。

## 复核材料与复现

- `assets/handover_overlap_20261117/metrics.json`：全30条每窗口结果、终端比较、当前目标比较与敏感性分析。
- `assets/handover_overlap_20261117/per_episode.csv`：每条Recovery的最佳连续2秒配对，含两套episode、帧与误差。
- `assets/handover_overlap_20261117/comparison.png` / `.svg`：可导出的图表。
- `assets/handover_overlap_20261117/source_manifest.json`：源数据、元数据和URDF摘要。

仅生成分析结果的命令，不启动机器人：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
PYTHONPATH=. /home/kuavo/miniforge3/envs/lingbotvla/bin/python report/assets/handover_overlap_20261117/analyze.py
MPLCONFIGDIR=/tmp/handover-matplotlib PYTHONPATH=. /home/kuavo/miniforge3/envs/lingbotvla/bin/python report/assets/handover_overlap_20261117/review.py
```

![统计图](assets/handover_overlap_20261117/comparison.png)
