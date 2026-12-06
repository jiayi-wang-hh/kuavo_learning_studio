# Handover Progress Monitor 与进度条件控制

更新日期：2026-11-29

本项目以 bottle handover 为试点，训练 progress monitor 识别 nominal skill 的执行阶段，并探索给 LingBot-VLA 输入阶段条件。目标是在 recovery 重新抓起瓶子后，让 nominal 从 P2 开始继续交接，适应恢复后机器人姿态和视觉观测与中断前不完全一致的情况。

目前已生成五阶段候选标注、训练离线分类基线，并完成阶段条件 VLA 训练与 HF 格式导出；实验性自动接续已接入菜单 10，真机接续尚未验证。

## 阶段定义

| 阶段 | 含义 |
|---|---|
| P0 | Episode 开始，右手接近瓶子，直到右手夹爪闭合前。 |
| P1 | 右手抓取并上举，主要为向上运动，左手移动较小；到右手转向交接准备前结束。 |
| P2 | 右手开始明显横向移动、腕部翻转，双手逐渐移动到交接位置。 |
| P3 | 左手拿住瓶子，右手松开，左手向篮子搬运。 |
| P4 | 左手松开，直到 episode 结束。 |
| Unknown | 观测不足或无法可靠确定阶段。 |

区间首尾帧均包含；P2 从 P1 最后一帧的下一帧开始。此处阶段名称与现有部署配置中的 process 名称没有对应关系。

## 数据与标注

Normal 数据集位于 `/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot`，包含 51 条 episode、13,978 帧，频率为 10 Hz；数据包括三路相机、14 维双臂状态和两个夹爪状态。Recovery 示教包含 30 条 episode、6,423 帧。标注使用 normal 数据；recovery 后的状态仍需单独评估。

五阶段候选标注保存在 `outputs/handover_progress_five_phase_v5/episode_*.json`。其中 12 条 P1 结束帧采用用户指定的帧，其他边界基于夹爪命令、反馈和运动学自动生成；每条标注记录了来源。所有结果仍为草稿，尚未逐条视觉复核。夹爪命令、反馈及末端 FK 是代理信号，不能单独证明瓶子被持稳或交接成功。尤其 P3、P4 目前以释放命令作为候选边界，实际夹爪可能有延迟。

Episode 35 和 37 因数据质量只从 progress 相关训练排除，其原始数据与标注保留。`outputs/handover_progress_five_phase_v5/progress_training_manifest.json` 记录 49 条候选和 2 条排除项；它本身不会执行过滤，训练数据构建必须读取并落实清单。数据按 episode 划分，避免相邻帧泄漏；应另行准备独立的 recovery 后测试数据。

查看和复核标注：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  tools/annotate_handover_progress.py --scheme five-phase-v5 \
  --output outputs/handover_progress_five_phase_v5
```

在运行机器的浏览器中打开 `http://127.0.0.1:8765`。该工具不修改源数据。标注结果亦可通过 `tools/apply_handover_progress_examples.py` 重新生成到新目录；脚本使用临时目录生成自动候选，不覆盖已有标注。

## Progress Monitor 基线

已建立独立视觉与状态离线基线：三路相机分别使用 ImageNet 预训练 ResNet-18 提取冻结特征，拼接 16 维状态，训练类别平衡逻辑回归；同时训练仅状态基线。每 10 帧采样一帧，以 episode 为单位按固定 seed 42 划分 33 条训练、8 条验证、8 条测试，排除 episode 35、37。划分、标注及权重来源见 `outputs/progress_monitor_baseline_v1/split.json`。

验证集准确率 / 宏 F1：仅状态 0.893 / 0.880，视觉加状态 0.893 / 0.886。视觉加状态的 P0–P4 召回率分别为 0.98、0.62、0.88、0.98、0.94，P1/P2 混淆较多；完整结果见 `outputs/progress_monitor_baseline_v1/metrics.json`。

这些结果是探索性的：部分标签为未经全面复核的自动候选，标注规则参考过跨划分示例；两种模型均已查看测试结果。采样频率为 1 Hz，不能精确衡量边界延迟。Unknown 不参与分类训练，现有结果也不能证明异常或 recovery 状态的检测能力。

重训基线：

```bash
CUDA_VISIBLE_DEVICES=1 /home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  progress_monitor/train_baseline.py --device cuda --stride 10 \
  --output outputs/progress_monitor_baseline_v1
```

同一输出目录会复用特征缓存并覆盖模型和指标；不同实验应使用新目录。

## LingBot 特征路线

还可复用当前 LingBot-VLA 的视觉 prefix，训练 Handover 五阶段线性 probe。Handover 使用自己的标签、checkpoint 和归一化参数，不能直接使用 Package 的六类模型。已完成 1 Hz 特征提取和离线 probe 训练；验证集准确率为 0.916，宏 F1 为 0.917。模型和完整指标位于 `outputs/progress_monitor_lingbot_v1`，提取特征位于 `/tmp/handover_progress_lingbot/handover_stride10`，临时目录可能被系统清理。该结果同样受草稿标签和非独立测试集限制。训练入口为 `progress_monitor/prepare_handover_lingbot_labels.py`、`extract_lingbot_features.py` 和 `train_handover_lingbot_probe.py`。该路线尚未接入在线 monitor，也未验证 Unknown 或分布外检测。

## Recovery 接续与阶段控制

Recovery 的候选出口为：右手稳定持瓶并已离开桌面，左手尚未接管，机器人停稳且观测新鲜。若无法确认持瓶或观测冲突，应暂停；夹爪闭合不等于持瓶。满足条件后，清空旧动作缓存，将 nominal 的目标条件指定为 **P2 开始**，由策略根据当前画面和机器人状态继续交接。

阶段条件不是跳转到示教的固定帧，也不保证任意 recovery 终点都可接续。当前固定接续姿态可作为对照；若直接条件接续不能覆盖实际偏移，需要补充 recovery 后接续示教，必要时再研究过渡策略。

从已有 normal checkpoint 出发，计划首先使用任务文本加阶段条件进行 LoRA 微调，并与原模型对照。训练时阶段对应当前观测；动作 chunk 可跨阶段，需单独评估边界附近的行为。该方案尚未验证是否能有效控制模型进度。

## 后续验证

1. 复核标注边界与各阶段样本分布，完善按 episode 划分及 recovery 后测试集。
2. 完成 LingBot 特征 probe 的训练与独立评估，测量各阶段召回率、边界误差及延迟。
3. 对相同观测改变阶段条件，比较原 VLA 与条件 VLA 的输出，再评估正常任务能力。
4. 先影子运行，再在受控条件下比较固定姿态接续、原模型直接接续、人工指定 P2 的条件模型，以及 monitor 加条件模型。
5. 记录接续成功率、掉瓶、错误阶段接续、人工干预和动作突变。低置信、观测不新鲜或状态冲突时暂停，不将阶段预测当作安全保障。

### 14.3 LingBot 结果与限制

49 个 episode（33/8/8）在 GPU 0 上以 10 帧间隔提取视觉 prefix，共 1366 帧；特征副本保存在 `outputs/progress_monitor_lingbot_features_v1`，模型及指标位于 `outputs/progress_monitor_lingbot_v1`。线性 probe 使用训练集归一化和类别平衡；仅使用 LingBot 视觉 prefix，未显式拼接机器人状态。整套特征提取约 68 秒（不含模型加载约 113 秒），GPU 峰值约 8.25 GiB；这不是单帧线上端到端延迟。

| 数据 | 采样帧数 | 准确率 | Macro F1 | P0/P1/P2/P3/P4 召回 |
|---|---:|---:|---:|---|
| 验证 | 215 | 0.916 | 0.917 | 0.98 / 0.70 / 0.92 / 0.96 / 1.00 |
| 测试（探索性） | 216 | 0.949 | 0.946 | 0.98 / 0.90 / 0.93 / 0.94 / 1.00 |

验证集中 37 个 P1 采样帧中 11 个被判成 P2；完整混淆矩阵见 `metrics.json`。`boundary_metrics.json` 按每 episode 计算各阶段首次预测帧与首次采样草稿标签帧的差值，验证集 P2 的绝对误差中位数 15 帧（1.5 秒）；受 10 帧采样间距、草稿标签以及首次误判影响，不等同稳定在线切换延迟。单线程 CPU 上仅标准化与分类头测得中位约 0.134 ms、P95 0.137 ms（500 次）；不包含相机、VLA 特征推理、通信及队列。

这些数字不足以证明自动接续可用：没有逐帧真实标签、没有独立 recovery 后/OOD 测试、没有端到端时延、未设经异常数据验证的 Unknown 阈值和时序逻辑，也未接入在线 monitor。下一步应先评估 P1/P2 边界与 recovery 终点，并在独立数据上验证，再开展影子运行。

## 实验室部署与真机测试流程（当前状态与后续验收）

### 当前是否可以直接测试新 Monitor

**目前不能通过现有 Handover 启动命令在线测试本次新 monitor，也不能用它自动选择 P2。** 本次产物 `outputs/progress_monitor_lingbot_v1/model.joblib` 是离线五分类 sklearn probe；现有 `progress_monitor/online_monitor.py` 的 `VisionProbe` 要求 Package 的六分类 PyTorch checkpoint、Package 的类别顺序及 provenance。不能把这个 joblib 直接传入 Package 的 `--progress_monitor_checkpoint`，也不能把当前 Handover 配置中的 `resume_processes: P3` 当作本次新 P3。

下面分为：**A. 现在可做的离线检查和原流程基线；B. 在线接入完成后的测试方案**。B 是验收计划，不是目前可直接运行的命令。本次未启用或改动机器人、服务端、skill 切换或安全配置。

### A1. 实验室离线检查（无 ROS、无机器人动作）

在项目根目录执行，检查模型、类别、划分和一条已保存的 Handover 特征。该检查不加载 VLA，也不连接机器人：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python - <<'PY'
import joblib
import numpy as np

model = joblib.load('outputs/progress_monitor_lingbot_v1/model.joblib')
path = 'outputs/progress_monitor_lingbot_features_v1/val/episode_002.npz'
with np.load(path) as d:
    i = np.flatnonzero(d['feature_valid'] & d['valid'] & ~d['overlap'])[0]
    x = d['features_vision'][i:i+1].astype(np.float32)
    prob = model['classifier'].predict_proba(model['scaler'].transform(x))[0]
    print('frame:', int(d['frame_index'][i]))
    print('probabilities:', dict(zip(model['classes'], map(float, prob))))
    print('predicted:', model['classes'][int(np.argmax(prob))])
    assert np.isfinite(prob).all() and np.isclose(prob.sum(), 1.0)
PY
```

检查输出是五类 P0–P4 且概率有限并约为 1；这只证明文件和离线推理可用，不代表实时图像对齐或真机准确率。

### A2. 核对原 Handover 基线配置（不启动模型、ROS 或动作）

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m kuavo_deploy.src.scripts.script_skill_demo \
  --config configs/deploy/deploy_lingbot_handover.yaml --preflight
```

2026-11-29 本次执行通过，输出 `preflight_no_model_no_ros_no_motion`；normal 为 Handover LingBot checkpoint `global_step_39285`、端口 5577、horizon 25。**当前文件解析出的 fallen recovery 是 π0.5，路径为 `/home/kuavo/yushan/LeTools-Learning/kuavo_model/external_models/openpi/checkpoints/pi05_real_bottle_handover_failure_lora/run1/49999`，不是本文旧版本提到的 LingBot recovery。** 进实验室时以当次 preflight 解析结果为准，核对 checkpoint、端口、相机及机器人配置是否就是本次打算使用的版本。preflight 不验证模型能够加载、不保证相机和机器人在线，也不证明机械运动安全。

### A3. 原 Handover 流程基线（会发机器人动作）

这一步只在你准备好实际执行原流程、现场机器人与工作区已经检查、其他控制器没有同时发动作时进行。**它不会运行新五分类 monitor，也不会对 nominal 指定 P2。** 沿用 [Handover 流程报告](22_BOTTLE_HANDOVER_VLM_VLA_PIPELINE.md) 中实际适用的服务启动方法，先核对当次 server manifest 和各服务就绪，然后由操作者运行：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  -m kuavo_deploy.src.scripts.script_skill_demo \
  --config configs/deploy/deploy_lingbot_handover.yaml --execute
```

`--execute` 会操作机器人；`--preflight` 才是不发动作的检查。不要让多个控制程序同时操作同一机器人。记录 normal 和 recovery checkpoint、运行配置、操作员、日期、示教/场景条件，以及 `outputs/handover_skill_demo/<session>/decisions.jsonl` 和 monitor 图像路径；结合画面检查右手真实持瓶、是否掉瓶、切换和最终任务结果，不能仅用夹爪闭合当作持瓶证据。该基线运行不产生本次五分类预测。

### B1. 实现在线接入并离线验收（待实现）

1. 给 Handover 建立独立五分类 probe 加载接口，明确类别 P0–P4、Handover normal checkpoint、三相机顺序、训练归一化和任务文本；禁止把 Package 六类权重与本模型混用。可将逻辑回归权重及训练集标准化参数转换为严格校验的轻量 PyTorch 头，或实现等价的受控加载器。
2. 从**同一次** normal VLA 推理的 vision prefix 提取 2048 维特征；绑定 observation ID、相机和机器人状态时间戳、模型版本、概率及延迟。处理输入预处理和相机缺失的一致性，不能拿新图给旧预测重新标时间。
3. 用保存的离线特征逐帧回放，比较新在线头与 `model.joblib` 的五类概率；检查类别顺序、标准化、数值误差及样本绑定。再运行 inference-only A/B：同一观测、固定随机状态，开/关 monitor 的动作输出应一致，且不发送动作。
4. 先以只记录方式启用，不影响动作、skill 切换或现有保护；记录 monitor 状态和失效原因。正常/异常行为、缺帧、旧帧、队列溢出和服务断连须覆盖。此前 Package 的 fail-open 语义不能直接用作之后的自动切换安全策略。

完成前不要把本节描述视为在线功能已具备。接入后需另行在本报告补充经过实际运行验证的启动命令和日志路径。

### B2. 现场影子运行（在线接入及上述验收完成后）

1. 在无动作的条件下确认三相机、机器人状态、时间戳和 monitor 日志能持续更新，记录实际预测频率；本模型使用 VLA 推理前缀，预测频率可能是新 action chunk 的频率而非相机帧率。
2. 先做少量正常 handover，monitor 只旁路记录。对齐现场视频与五类概率，重点查看 P1 上举末段和 P2 横移开始，记录人工复核的真实边界、误报和延迟；观察旧帧、遮挡及连续预测跳变。
3. 在现场流程允许的受控条件下收集 recovery 结束画面与状态，记录右手实际持瓶、左右手状态和恢复终点；离线独立标注后评估该分布的预测。抓空、掉瓶、遮挡及未离桌需要单独记录，不能靠正常示教准确率代替。
4. 分别统计每阶段召回/混淆矩阵、每 episode 的 P1→P2 边界误差、错误高置信预测、相机帧龄和从观测到预测的端到端延迟。当前 1 Hz 离线结果和仅分类头的 0.134 ms 不代表上述在线指标。

### B3. P2 接续试验（条件策略实现且单独验收后）

目前 progress-conditioned nominal VLA 尚未训练或部署，指定 P2 只是一项计划。先在不让 monitor 控制切换的情况下验证人工指定 P2 的条件策略，再与现有固定接续流程、原 nominal 直接接续做同条件对比。只有在 recovery 结束并确认机器人停稳、观测新鲜、右手有充分持瓶证据且当前状态处于已验证的接续范围后，才考虑进入候选接续；信息不足则暂停。记录是否掉瓶、是否接续成功、人工干预、预测与实际阶段及动作突变。具体阈值需通过验证数据和现场实验确定，不能把离线分类置信度当作物理持瓶或路径安全证明。

## 阶段条件 LoRA 训练

训练入口为 `progress_conditioned/train_handover.py`，配置为 `progress_conditioned/handover_phase_lora.yaml`。从已合并的 normal `global_step_39285/hf_ckpt` 加载基础权重，重新注入 LoRA，使用原始 50 步动作监督、图像、机器人状态与任务指令。对于当前帧，根据标注追加 P0–P4 阶段文本；chunk 允许跨阶段，不改变动作或 padding 掩码。标注 Unknown 的样本跳过。只使用既有划分的 33 条训练 episode，35/37 及验证、测试 episode 不进入训练；当前共有 9,185 帧。标签仍是草稿，须把结果作为探索性实验。

训练与评估的阶段文本必须一致：

| 阶段 | 附加到原任务后的文本 |
|---|---|
| P0 | `Current stage P0: Approach the bottle with the right hand.` |
| P1 | `Current stage P1: Grasp the bottle with the right hand and lift it.` |
| P2 | `Current stage P2: Move and turn the right hand to prepare the handover.` |
| P3 | `Current stage P3: The left hand holds the bottle; move it toward the basket.` |
| P4 | `Current stage P4: Release the bottle with the left hand.` |

先在项目根目录执行预检；它核对数据集、标签及划分的哈希，检查排除项、checkpoint 索引和 token 长度：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  progress_conditioned/train_handover.py --preflight
```

预检通过后，使用空闲 GPU 启动训练。以下示例使用物理 GPU 1、单卡，按机器实际情况设置 `CUDA_VISIBLE_DEVICES`。配置采用 batch 16、学习率 1e-5、10 epoch，每 2 epoch 保存一次 DCP checkpoint；显存是否足够需在实际 GPU 上确认。训练输出为独立目录，开始新实验前请确保该目录不存在或指定新的 `--train.output_dir=绝对路径`；此配置 `enable_resume: false`，不会自动恢复已有实验。

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio/kuavo_model/external_models/lingbot-vla
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE=/tmp/handover_phase_hf_cache
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=1 \
  /home/kuavo/jiayi/kuavo_learning_studio/progress_conditioned/train_handover.py \
  /home/kuavo/jiayi/kuavo_learning_studio/progress_conditioned/handover_phase_lora.yaml
```

需要导出推理权重时，将下面的 `global_step_实际步数` 替换为训练生成的 checkpoint 目录名；目标路径必须是新的输出路径。导出会把本次 LoRA 合并进 normal 基础权重：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio/kuavo_model/external_models/lingbot-vla
/home/kuavo/miniforge3/envs/lingbotvla/bin/python scripts/mereg_dcp_to_hf.py \
  --load-dir /home/kuavo/jiayi/kuavo_learning_studio/outputs/handover_phase_lora_v1/checkpoints/global_step_实际步数 \
  --save-dir /home/kuavo/jiayi/kuavo_learning_studio/outputs/handover_phase_lora_v1/export_实际步数 \
  --model_assets_dir /home/kuavo/jiayi/kuavo_learning_studio/outputs/handover_phase_lora_v1/model_assets \
  --ckpt-manager dcp --merge-lora
```

阶段条件训练及 HF 导出已完成，菜单 10 的实验性接入见文末；模型动作对照仍未实现。训练前预检和真实样本加载已确认 P0/P1/P2 边界处条件文本变化，动作及 padding 与原数据一致。模型对照应使用同一未参与训练的 episode、观测和执行设置，分别评估原模型与新模型，并检查不同阶段条件下的动作变化；当前保留的测试集已有探索性结果，不能当作完全独立的最终评估。

## P1/P2 提前判断探索（2026-11-29）

检查 1 Hz 原模型验证集 11 个 P1→P2 错误，集中在 episode 21、36、39、41，最早发生在自动 P1 结束标签前 2.5 秒；不少 P2 概率大于 0.98，不能假设提高置信度阈值即可解决。四条的边界均为自动候选；头相机关键帧对照见 `report/assets/handover_progress_review/p1_boundary_validation_examples.jpg`。部分画面中的交接准备看起来早于自动标签，但画面抽查不能单独建立精确真值，不能据此宣布模型正确或修改验证标签后当作独立证明。

探索在同一 episode 划分、草稿标签上进行，训练集拟合标准化，使用验证集的 P1/P2 平均 F1 选择视觉、视觉+状态、视觉+状态与因果历史（过去 0.5、1 秒关节/FK 变化）及正则化。2 Hz 另对用户给出边界的训练 episode 的 P1/P2 样本尝试 1/3/6 倍权重，以及不使用其他 episode 的 P1/P2 标签。仅使用过去和当前状态；episode 起点历史不足有显式标志。结果均为离线探测，所用验证集已参与调参、测试集此前也已查看，不是独立泛化评估。

| 实验 | 验证 P1 召回 | 验证 P2 召回 | 验证 macro F1 | 备注 |
|---|---:|---:|---:|---|
| 原 LingBot 视觉，1 Hz | 0.703 | 0.917 | 0.917 | 固定原基线 |
| 视觉+状态+历史，1 Hz | 0.730 | 0.938 | 0.926 | 验证集选择后；37 个 P1 帧中 10 个判 P2 |
| 视觉+状态+历史，2 Hz | 0.689 | 0.969 | 0.918 | 验证集选择后；74 个 P1 帧中 22 个判 P2 |

2 Hz 对应验证 2、23 与探索测试 7、14 四个用户给定 P1 边界，P2 首次采样预测相对对应首个 P2 采样帧误差依次为 0、+10、0、0 帧；只有四条，不能据此证明泛化。在自动标签的验证 episode 21、36、39、41 上，2 Hz 模型 P2 首次出现仍早 25、25、25、30 帧。这里的首次出现不是经过稳定机制的在线切换时刻。

额外对已选 2 Hz 分类器的 P1 分数增加偏置作离线灵敏度分析：偏置 4 时验证 P1 召回 0.743、P2 召回 0.958，但探索测试 P2 召回从 0.959 降至 0.843，部分 P2 首次预测更晚。偏置选择已查看验证和测试，且不会自动校准概率，**不用于部署或宣称修复**。完整结果和决策偏置诊断分别在 `outputs/progress_monitor_temporal_stride5_v3/results.json`、`p1_decision_bias_diagnostic.json`。

当前结论：增加状态/历史没有可靠解决 P1→P2；自动边界质量和训练数据量是需要优先处理的疑点，不应只用分数偏置提高表面召回。保留原模型和新候选，不替换线上系统。下一步先独立复核更多 P1/P2 边界与 recovery 后数据，建立未参与规则和调参的 episode/采集场次测试，再复训并评估真实边界误差与在线延迟。

重现实验（需先按原训练流程提取并保存 2 Hz 特征；新输出目录）：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  progress_monitor/experiment_handover_temporal.py \
  --features outputs/progress_monitor_lingbot_features_stride5_v1 \
  --stride 5 --output outputs/progress_monitor_temporal_stride5_new
```

## 误判帧对 Recovery→Nominal 状态对齐的影响（离线分析）

检查原 LingBot 视觉 probe 验证集中 11 个草稿标签为 P1、预测为 P2 的采样帧，分布在 normal episode 21、36、39、41。将每帧与 30 条 recovery 示教的最后实测帧，按双臂 14 关节 RMSE 寻找最近的 recovery 终点；同时比较各自 normal episode 的草稿 P2 起点。头相机和右腕画面见 `report/assets/handover_progress_review/misclassified_vs_recovery.jpg`，每帧和配对数据见 `misalignment_analysis.json`，可复现脚本见 `analyze_misalignment.py`。

四条轨迹中各选最早误判帧：

| Normal 误判帧 | 草稿 P2 起点 | 相对该 P2 起点左右末端距离/cm | 最近 Recovery 终点 | 14关节 RMSE/rad | 相对该 Recovery 终点左右末端距离/cm |
|---|---:|---|---|---:|---|
| 21/110 | 131 | 5.6 / 6.4 | 22/164 | 0.276 | 12.5 / 13.2 |
| 36/120 | 146 | 12.1 / 1.7 | 17/183 | 0.227 | 10.9 / 14.0 |
| 39/90 | 108 | 12.4 / 9.2 | 18/161 | 0.174 | 12.4 / 11.0 |
| 41/110 | 133 | 8.0 / 6.6 | 17/183 | 0.276 | 14.4 / 11.7 |

这些样本画面均可见右手握瓶、左手尚未接管，在粗粒度任务语义上与目标 recovery 出口相近，但近邻仍存在左右臂偏差及瓶身相对手的姿态差异。数值只是 URDF 在 base_link 下的末端坐标系原点距离，不是瓶子/指尖距离、碰撞距离或可切换阈值；最近匹配逐帧单独选择，只是离线最佳情况。草稿 P2 标签尚未经全部人工复核，不能把全部偏差称为真实误判。Recovery 30 条是 recovery 示教终点，不是当前 π0.5 实机运行已通过出口门槛的终点；没有在它们上运行 progress 分类器或 nominal policy。

**工程解释：** 上述 LingBot 特征 monitor 未接入菜单 9；菜单 10 使用的是独立的 ResNet 视觉与状态 monitor，且阶段条件 VLA 已在菜单 10 中实验性接入。上述误判分析不能直接视为菜单 10 所用 monitor 的在线表现。如果未来直接将“预测 P2”作为对齐完成信号，这些例子表明同一预测可覆盖不同双臂及持瓶几何，存在错误接续风险；但本分析不证明任何具体接续会失败。若恢复后人为固定指定 P2，误判本身并不直接改变目标阶段；真正待验证的是给定当前图像和状态时 P2 条件策略能否适配该状态。应把阶段分类与持瓶、双臂/瓶体几何、当前观测有效性及策略能否接续分开验证，并在收集到真实 recovery 出口与接续结果后开展影子/受控测试。

## Recovery 出口与 Nominal 接续候选：示教对照（2026-11-29）

离线读取 30 条倒瓶 recovery 示教和 51 条 normal 示教；normal 排除 35/37，仅取 v5 草稿标签中 P1 最后 30 帧和 P2 最初 40 帧、右手反馈≥0.25/命令≥0.5、左手反馈和命令≤0.15 的帧，共 3271 帧；这些门槛仅用于检索，不证明持瓶。各 recovery 取最终帧与最后 20 帧中仍满足右夹爪闭合代理的样本，分别按双臂 14 关节 RMSE 匹配 normal 候选。全部为示教离线比较，没有运行策略、ROS 或机器人。

30 条 recovery 最终帧的最近 normal 候选有 28 条处于草稿 P2；最近匹配的双臂关节 RMSE 中位 0.186 rad，左/右末端原点距离中位分别 8.6/11.3 cm。最后 20 帧内取逐条最佳关节匹配时，中位 0.143 rad、7.7/8.3 cm；24/30 的最近 normal 在 P2。逐条自由选择未来窗口的结果属于离线理想下界，不能当作实时可观察的退出规则或保证状态安全。严格示例条件（各关节差≤0.15 rad、两末端各≤5 cm）最终帧 0/30；该条件只是敏感性分析，不是实际安全阈值。

以 recovery episode 25/frame 173 和 normal episode 34/frame 113 为可视化代表：normal 的草稿 P2 从 frame 109 开始；关节 RMSE 0.089 rad、最大单关节差 0.195 rad、左/右末端原点距离 7.0/7.9 cm。Recovery 17/frame164 与 normal 34/frame108 也是候选，RMSE 0.105 rad、左/右 6.3/5.5 cm；normal frame108 为草稿 P1 最后一帧。参照样例不构成通用目标或动作指令，必须考虑真实瓶子相对抓握姿态、双臂和环境。8 组多视角代表图见 `report/assets/handover_resume_analysis_20261129/representatives.jpg`，所有配对及方法见 `results.json` 和 `analyze.py`。

当前接续配置文件 `configs/deploy/handover_normal_early_resume.json` 的代表帧实际为 normal episode 3/frame 140；30 条 recovery 示教终点到它的左/右末端原点距离中位 21.2/17.0 cm、关节 RMSE 中位 0.422 rad。旧报告 24 中 3/114 的数字属于当时历史版本，不能用于声称当前配置仍是 3/114。这些差距也不是路径安全结论。

建议将 recovery 的候选退出定义为：右手重新抓起瓶子、确认瓶子离开桌面并稳定持握、左手未接管，在上抬后接近交接准备的区域停稳；不能仅依据右夹爪闭合或离示教终点若干帧来认定。Nominal 语义上从 P1 末段/P2 初段的“右手持瓶，准备横移翻腕、左手开始接近”继续；normal 34 的 108–119 帧可作为一个候选窗口，而非所有样本强制插值到某一帧。离线最近样例不证明可实时判断持瓶、不证明 π0.5 真实输出等同示教终点、不证明当前 normal 或未来 P2 条件策略能续接，更不构成桌面/双臂避障。必须采集实际 recovery 出口、验证持瓶与瓶体相对姿态，进行不发动作的预测回放及受控接续对照；任何不确定状态应暂停。

## 真机验证阶段条件 VLA

### 当前状态和验证目标

训练已完成并导出 HF checkpoint：

```text
/home/kuavo/jiayi/kuavo_learning_studio/outputs/handover_phase_lora_v1/export_5740
```

训练配置为 10 epoch，checkpoint 名称为 `global_step_5740`；目录中存在模型索引及两个权重分片。仅凭文件存在不能证明模型已正确加载或接续有效。现有 Handover 服务配置仍指向原始 normal checkpoint，`normal_instruction` 是固定的原任务文本；现有 recovery→normal 路径还会使用配置的固定接续姿态。菜单 10 的实验性阶段条件接入现已实现；实际模型服务、完整假服务切换和真机尚未验证，详见文末最新状态。

因此，当前原有真机 Demo 可以验证原系统基线，不能验证“阶段条件模型从 recovery 出口按 P2 接续”。单独替换 checkpoint 或把整场任务的固定文本改成 P2，也不能构成该验证：前者未输入阶段条件，后者会让正常任务开始时就一直收到 P2。

### 1. 先进行离线与不发动作的检查

1. 核对 `export_5740` 与对应训练配置、normal 归一化统计、三路相机顺序、16 维状态及任务文本。正常模型训练中 P2 使用的完整文本为：

   ```text
   Pick up the bottle with right hand, hand it over to left hand, then put it in the basket. Current stage P2: Move and turn the right hand to prepare the handover.
   ```

2. 使用相同已保存观测，分别对原模型和新模型做离线动作预测；新模型比较无阶段文本与 P0/P1/P2 等条件。固定观测、状态和推理设置，并在可能时固定随机种子；记录预测 chunk 与首步动作。比较与示教动作的差异、关节及夹爪变化，单独检查阶段边界附近和持瓶状态。相同画面下观察预测变化仅用于判断条件是否产生影响，不证明闭环可行。现有工具尚未完成该套新旧模型条件对照，不能将其视为已执行。
3. 在机器人不接收动作的影子模式采集真实新鲜图像和状态，记录 monitor 输出、预计阶段文本、模型预测与时延。必须确保预测不会通过控制器下发；当前代码尚无完整的此模式，需先实现并核对日志。

### 2. 核查原系统基线

原配置和原模型可用以下命令进行**只读预检**，不会加载模型、启动 ROS 或发送机器人动作：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m kuavo_deploy.src.scripts.script_skill_demo \
  --config configs/deploy/deploy_lingbot_handover.yaml --preflight
```

预检只验证配置解析，不证明硬件可用、模型可加载或轨迹安全。原系统的服务启动和现场步骤见 [Bottle Handover 流程报告](22_BOTTLE_HANDOVER_VLM_VLA_PIPELINE.md)。其当前实际配置应以 `configs/server/lingbot_handover_skills.yaml` 和 `configs/deploy/lingbot_handover_demo.yaml` 为准，特别是 recovery 模型和接续姿态可能不同于历史报告。整个流程只能有一个控制器控制机器人。

### 3. 实机对照方案（阶段条件接入后）

接入完成并通过不发动作检查后，以相同任务摆放、瓶子和观测配置做以下对照。先确认急停、现场空间、传感器和现有安全监控正常；不因进行实验而放宽已有安全阈值。

| 组别 | Normal | Recovery 后接续 | 目的 |
|---|---|---|---|
| A | 原 checkpoint，原任务文本 | 当前固定接续流程 | 现有基线 |
| B | 新 checkpoint，人工提供与当前阶段一致的文本 | 保留可审计的受控接续设置 | 检查阶段条件模型的正常任务能力 |
| C | 新 checkpoint，当前阶段文本 | 满足出口检查后人工指定 P2，先从受控持瓶状态接续 | 检查 P2 条件是否帮助接续 |
| D | 新 checkpoint，阶段由 monitor 提供 | recovery 后 P2 接续 | 最终自动方案；仅在前面结果可接受后开展 |

每次 recovery 后确认机器人已经停稳、图像和状态新鲜，且有充分证据表明右手持瓶、瓶子离桌、左手尚未接管；遮挡、证据冲突、掉瓶或状态超出已验证范围时暂停。夹爪闭合反馈、分类器阶段标签及固定关节姿态均不单独证明持瓶或无碰撞。清空旧动作 chunk 后才使用新条件，首段动作应由已验证的接管及现有安全检查约束。开始时让操作人员观察并准备急停，逐步扩大出口姿态变化；不能在机器人正运动时靠改配置或重启客户端来切换阶段。

记录 checkpoint 和配置、任务初始状态、当前帧/时间、实际阶段、传入的完整 prompt、monitor 原始输出与置信度、recovery 退出证据、切换前后机器人状态、模型原始动作、实际发送动作、动作限制、成功/失败、掉瓶及人工干预。对同一设置做多次试验并记录次数；不能用单次成功说明稳健性。

### 4. 真机验证前仍需完成的工作

- 已为训练后的 checkpoint 创建独立配置；仍需在真实服务中核对模型与归一化加载、服务元数据及端口。
- 已实现基于五分类 monitor 的阶段文本与缓存清理；仍需完成完整假服务和现场验证。
- 实现不发动作的预测模式和日志记录；核实 prompt 确实进入模型预处理，而非只出现在配置文件。
- 菜单 10 沿用固定接续姿态，recovery 后指定 P2；必须先完成完整假服务验证，再测试真实 recovery 出口。
- 在满足以上条件并经过受控验证之前，不提供阶段条件模型的 `--execute` 指令，也不宣称已能按 P2 自动接续。

## 当前可执行的验证命令清单（2026-11-30）

以下命令适用于当前仓库实现。**菜单 9 仍为原模型和原固定指令的基线；菜单 10 已接入实验性阶段条件流程，菜单 11 为原预检。菜单 10 尚未完成端到端假服务与真机验证，详见文末最新状态。** 不要把菜单 9 的运行结果作为新模型或五阶段 monitor 的验证结果。命令中的 GPU 编号按现场空闲资源调整；不要同时启动两个机器人控制器。

### 1. 训练数据与阶段文本预检：不发动作

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  progress_conditioned/train_handover.py --preflight
```

核对 33/8/8 条 episode、排除 35/37、阶段文本及 72 token 上限。此命令核验训练用原始 checkpoint 索引，不加载新导出权重，也不做模型推理。

### 2. 原 Handover 流程预检：不发动作

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m kuavo_deploy.src.scripts.script_skill_demo \
  --config configs/deploy/deploy_lingbot_handover.yaml --preflight
```

检查输出中的 normal checkpoint、fallen checkpoint、端口、horizon 和接续配置是否与现场一致。此命令不加载模型、不启动 ROS、不发送动作，不证明路径无碰撞。

### 3. 原模型真机基线：会控制机器人

分别在三个终端启动；在当前机器对应环境可用、设备和急停已检查、工作区安全且没有其他控制器时执行。

终端 A，Qwen 服务（如果相同服务已运行，则复用并核对端口和模型）：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
CUDA_VISIBLE_DEVICES=0 /home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m vlm_test.qwen_service --port 5562 --precision bf16
```

终端 B，原 normal 和现有 recovery 服务；保持终端运行：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  -m vlm_test.skill_service --demo-config configs/deploy/lingbot_handover_demo.yaml --gpu 1
```

终端 C，启动菜单：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python kuavo_deploy/eval.py
```

输入 `configs/deploy/deploy_lingbot_handover.yaml`。选择 **1** 会插值到 start bag 第一帧并回放 bag 到工作位，会发送机器人动作；选择 **9** 运行原模型 Handover + recovery，会持续发送动作；选择 **11** 仅运行原配置预检；菜单 **10** 是尚待端到端验证的 progress 实验。选择 1 前需检查 bag 轨迹及现场，不将其视为只读操作。终端交互中 `s` 发送停止信号，现场仍须准备物理急停。记录成功、掉瓶、干预及 `outputs/handover_skill_demo/` 下的日志。

### 4. 新模型和 monitor 的验证

`outputs/handover_phase_lora_v1/export_5740` 是新条件模型。菜单 9 继续使用原模型；菜单 10 的实验性接入及其验证限制见下节。

完成接入后依次验证：五阶段 monitor 只观察并记录预测；新旧 VLA 在相同离线观测上对照；现场人工指定阶段的新 VLA 与原模型对照；最后才验证 recovery 后 P2 接续与 monitor 联动。每阶段需核对传入 prompt、输出、时延和实际下发动作；未完成之前不得把旧菜单 9 或只替换 checkpoint 当成该验证。

## 菜单 10：Handover Progress 实验接入状态

菜单 1 保持前往工作位，菜单 9 保持原 Handover；菜单 10 使用独立 progress 配置，原菜单 10 的只读预检移至菜单 11。菜单 10 只支持 `configs/deploy/deploy_lingbot_handover.yaml`。新实验使用 `export_5740`、端口 5587 和原 recovery 端口 5588，独立 manifest 与日志路径，不能与菜单 9 同时控制机器人。

该实验使用独立 ResNet18 视觉 + 状态五分类基线，输入头和双腕相机及 16 维状态。分类头已转换为不依赖 sklearn 的数值权重；训练 backbone 哈希在加载时检查。当前在线图片使用 PIL bicubic 缩放，训练时使用 ffmpeg 缩放，输入并非严格一致。离线缓存特征上的分类头与原模型概率差异最大约 1.7e-7；episode 0 抽取的 5 帧在线预处理与离线缓存预测类别一致，但不构成全数据或实机等价验证。

普通执行时，分类器概率需 ≥0.94；初始 P0 和每次向后单阶段变化需 3 个不同头相机帧确认，不允许跳阶段或倒退。低置信、跳阶段、旧帧和不稳定期间不提交新动作；等待 15 秒未稳定则停止实验。切换条件前严格 reset normal 服务缓存，之后发送原任务文本加训练时使用的对应阶段文本。Recovery 退出并完成现有停稳与场景确认后，清除 normal 缓存并指定一次 P2，后续继续监测。该退出沿用菜单 9 的现有固定姿态和 `held_exit_evidence: any` 规则，未新增独立持瓶或碰撞验证；反馈闭合、姿态和分类结果均不证明瓶子物理持稳。预测、置信度、图像时间、实际阶段文本及切换事件记录在 `outputs/handover_progress_demo/<session>/decisions.jsonl`。

**当前尚未完成完整假服务测试、真实模型加载或机器人验证。** Handover 现有回归中两项失败：一项测试仍期望当前 OpenPI recovery checkpoint 带 LingBot 的 `merge_provenance.json`，另一项对视觉 ready 投票的预期与当前实现不一致。应在解决和复核这些问题后再做现场实验；不能把现有配置预检当成实机验证。五分类器仅在 normal 草稿标注数据上训练，未证明能识别 recovery 后状态或分布外输入，置信度阈值也不是持瓶或动作安全保证。

### 菜单 10 的完整启动步骤

**当前状态：以下是真机实验的启动清单，并非已验证可安全执行的结果。** 在上面列出的两项 Handover 回归失败及完整假服务验证完成前，不建议执行会控制机器人的步骤。现场须确认急停可用、动作范围与 bag 轨迹安全，并确保没有其他程序控制机器人。菜单 1 和 10 都会控制机器人；服务预检和服务启动本身不发送机器人动作。

#### 0. 确认使用的 checkpoint 和端口

菜单 10 不需要手动分别启动两个 checkpoint；下文的 `skill_service` 会根据 `configs/server/lingbot_handover_progress.yaml` 启动并管理两者：

| 服务 | 权重 | 端口 | 执行 horizon |
|---|---|---:|---:|
| Normal LingBot 阶段条件模型 | `outputs/handover_phase_lora_v1/export_5740` | 5587 | 25 |
| Fallen Recovery π0.5 | `/home/kuavo/yushan/LeTools-Learning/kuavo_model/external_models/openpi/checkpoints/pi05_real_bottle_handover_failure_lora/run1/49999` | 5588 | 12 |
| Qwen 倒瓶/就绪视觉服务 | `/media/data/jiayi/hf_model/Qwen3.5-9B` | 5562 | — |

Progress monitor 在 Demo 控制进程中运行，使用 `outputs/progress_monitor_baseline_v1/handover_runtime_head.npz` 和本机 ResNet18 权重，不需要再启动一个 monitor checkpoint 服务。GPU 0/1 仅为下面命令的示例，按现场空闲情况调整。

#### 1. 预检配置：终端 A，不发动作

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m kuavo_deploy.src.scripts.script_skill_demo \
  --config configs/deploy/deploy_lingbot_handover.yaml \
  --demo-config configs/deploy/lingbot_handover_progress_demo.yaml \
  --preflight
```

输出应包含 `mode: preflight_no_model_no_ros_no_motion`、normal checkpoint `export_5740`、normal 端口 5587、fallen 端口 5588、`progress_experiment.enabled: true`。预检只校验配置和文件，不加载模型或验证机器人的运动。

#### 2. 启动 Qwen 服务：终端 A，不发动作

若端口 5562 已有对应模型和协议的 Qwen 服务，可复用；否则启动：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
CUDA_VISIBLE_DEVICES=0 /home/kuavo/miniforge3/envs/qwen35/bin/python \
  -m vlm_test.qwen_service \
  --model-path /media/data/jiayi/hf_model/Qwen3.5-9B \
  --port 5562 --precision bf16
```

等待服务完成加载，并保持终端 A 打开。该服务不启动机器人；菜单 10 要求它在 `http://127.0.0.1:5562` 可用。

#### 3. 启动 normal 和 recovery checkpoint：终端 B，不发动作

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/lingbotvla/bin/python \
  -m vlm_test.skill_service \
  --demo-config configs/deploy/lingbot_handover_progress_demo.yaml \
  --gpu 1
```

`--gpu 1` 指定两个策略服务使用的可见 GPU；根据显存和现场其他任务调整。等待终端显示两个 skill 就绪及 `Skills ready`，保持终端 B 打开。服务启动使用独立 manifest `outputs/handover_progress_skill_servers/current.json`；不要打印或公开其中的认证 token。模型服务日志位于 `outputs/handover_progress_skill_servers/` 下相应时间目录。此步骤加载权重，不发机器人动作。

#### 4. 机器人菜单：终端 C，会发送动作

先在可用的 ROS/机器人环境中激活 `lingbotvla`，使菜单子进程调用的 `python3` 也来自该环境：

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
python kuavo_deploy/eval.py
```

在提示输入配置时输入：

```text
configs/deploy/deploy_lingbot_handover.yaml
```

1. 选择 **1**：机器人插值到 start bag 第一帧并回放 bag，前往工作位。该步骤会发动作；等待完成并检查现场状态。
2. 选择 **10**：启动阶段条件 Handover + recovery 实验，**会持续向机器人发送动作**。不要先选 9；9 是原模型基线。
3. 如需停止，在菜单控制终端输入 `s`；异常时使用现场物理急停。按 `l` 查看最近日志。菜单 11 是原配置预检，不是菜单 10 实验预检；实验预检请用上面的第 1 步。

#### 5. 运行记录与退出

Demo 记录位于 `outputs/handover_progress_demo/<session>/decisions.jsonl`；关注 `progress_monitor_started`、`progress_prediction`、`progress_waiting`、`progress_condition_changed`、`progress_forced_resume`、`NORMAL_RESUMED` 和 `fault`。`progress_forced_resume` 表示 recovery 后请求 P2，并不证明成功持瓶或接续成功。若 progress 长时间不稳定、源帧过期或有异常，实验会停止或等待；不要把超时当作成功。

实验结束后先停止菜单任务，再在终端 B 输入 `q` 关闭本次 skill 服务；Qwen 服务若不再被其他任务使用，再在终端 A 用 Ctrl+C 结束。保留会话日志和现场结果供后续分析。
