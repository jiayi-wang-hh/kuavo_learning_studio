# 14. 持续 VLM 监测、A2 后授权切换与双臂独立锚点插值

> 2026-11-12 当前规则更新：anchor 和 bag_initial 均取消 Normal 的 A2／左夹爪周期授权门控。从启动开始，新鲜场景结果即可投票；仍需连续3次同类异常、停稳复核。Recovery成功退出所需的对应夹爪有效闭合→开启保持不变。下文涉及旧A2或松手授权的说明均已被本条取代。anchor入口仍要求历史锚点及当前双手张开，早期缺锚点会停止。

更新：2026-11-10。与 [report 13 完整流程](13_PACKAGE_SORTING_VLM_VLA_PIPELINE.md) 描述同一版本。
本次只修改代码和执行离线模拟，未启动模型或机器人。

## 当前流程

```mermaid
flowchart TD
    N[Normal 执行：记录反馈、已执行动作和 process] --> A{本轮 A2 已确认？}
    A -->|否| N
    A -->|是| V[授权切换：只计 A2 后新帧]
    V -->|normal| N
    V -->|连续3次 front/multi/right| S[停止 Normal、清缓存、停稳并复核]
    S --> L[左臂选择自己最近一次运动前的稳定张手姿态]
    S --> R[右臂选择自己最近一次运动前的稳定张手姿态]
    L --> I[依次直接限速插值；已到位的手臂保持]
    R --> I
    I --> K[执行对应 Recovery]
    K --> G[对应夹爪闭合后开启 + 新鲜场景复核]
    G --> E[直接插值回保存的双臂接续状态]
    E --> P[Normal 首个新 prefix 检查 P2a/P3]
```

front 同样在 A2 后才允许触发切换；现与 multi/right 统一使用双臂历史锚点入口和返回流程，不再使用 bag 右臂预定位。
当前双臂独立插值用于 front/multi/right，不再存在“缺锚点时继续左臂20秒”的分支。

## A2 如何确认

`vlm_after_a2.enabled: true`。使用现有 Normal Progress Monitor 和真实左夹爪反馈：

1. 本轮先观察张开基线。
2. 左手已提交闭合命令≥0.5、反馈≥0.25，持续≥0.3秒。
3. 之后命令和反馈都≤0.15，持续≥0.5秒。
4. 同时有绑定原观测的有效 P2 或后续阶段证据。

这确认的是“左臂放置/释放阶段已经过”的在线代理，不能证明包裹实际放置成功。
P2 进度或张手反馈单独出现，都不能授权切换；不要求每条轨迹有 flip。

Qwen 持续读取最新帧、判断并保存结果。A2 前只记录，不累积切换票数。
确认 A2 后清空旧票，只允许采集时间晚于授权边界的新帧参与投票；A2 前拍摄、
A2 后完成推理的结果不能触发切换。下一轮 P1 或左手开始新抓取时撤销切换授权，
但监测继续；下一轮重新确认 A2。Recovery 期间保持授权用于完成复核。

Demo 不再传 `--activation-file`，也不生成 `vlm_activation.json`；切换许可由控制器
内存中的 A2 状态和采集时间边界管理。Monitor 的独立 activation-file 接口仍保留。
`vlm_vote.switching_authorized` 记录该结果读取时是否获准进入投票；原始判断始终保存在 Monitor 日志。

## 左右臂分别找什么锚点

本次运行保存90秒历史，不使用外部固定姿态catalog，不绑定某一训练轨迹的A编号。

- 左臂：找到自己最近一次运动之前，持续≥0.3秒的稳定张手窗口。
- 右臂：独立进行相同搜索，窗口可以发生在另一个时刻。
- 只检查对应手臂的速度、位置变化、手部反馈及已执行手部命令；另一臂当时可以运动。
- 稳定窗口速度≤0.05 rad/s，关节范围变化≤0.015 rad，采样间隔≤0.3秒。
  速度以至少50ms的反馈跨度计算，避免放大高频编码器微小抖动。
- 以确认切换、停止Normal之前的时刻为截止点；停止后的人工停稳不能生成新的回退锚点。
- 进度不再限制“左臂必须P2a以后、右臂必须P1/P2”。Progress用于A2门控和接续检查。
- 若手臂没有运动或已在目标附近，不再移动它。

启动时先被动等待双臂稳定并记录初始反馈，因此首次循环也有机会获得早期空闲姿态。
这不是任意指定一个A0角度；夹爪张开和低速也不构成空间无接触的视觉证明。

## 如何回退及返回

1. 先选好左右臂各自目标，检查双手张开及两个目标的位移边界。
2. 按对应Recovery的执行臂优先，逐臂直接五次插值到目标；每次保持另一臂实测姿态。
3. 不遍历历史轨迹点，不回放旧action chunk，不发送夹爪开合命令。
4. 两个锚点可能来自不同时刻；记录各自源时间、目标和到位后的真实组合快照。
5. Recovery完成后也逐臂直接插值回此快照；不反向播放Recovery轨迹。
6. 新鲜normal复核和实测到位后清空Normal缓存；首个新prefix必须符合P2a/P3，
   两个不同新观测确认接续。P1或超时导致退出。

直接插值保留关节范围、速度/加速度、另一臂漂移、实际到位及现有SafetySupervisor检查。
当前整体目标位移上限为每关节2.0 rad；不再把旧的0.8 rad历史路径分段上限用于整个回退。
两臂参考来自不同时刻，现有保护不提供环境碰撞检测，需由操作者验证实际运行效果。

## Recovery 成功退出门槛

三个技能一致：front/multi 使用左夹爪，right 使用右夹爪。
必须在本次Recovery观察到有效闭合→开启，阈值与上述手部周期一致，且执行至少2秒，
并通过停止前后新鲜视觉复核。重复轮询同一header不累计时间；已确认开启且仍张开时，
慢推理间隔不会撤销完成。重新闭手会阻止退出。
超时、故障和人工停止属于中止，不计成功恢复。

## 配置、日志与使用

`configs/deploy/lingbot_skill_demo.yaml`：

- `vlm_after_a2.enabled: true`：持续分类，本轮A2之后才允许切换。
- `task_anchor.enabled: true`：front/multi/right的独立双臂目标选择和直接插值。
- `history_seconds: 90`，`candidate_seconds: 0.3`，`candidate_speed: 0.05`。
- `stationary_delta: 0.015`，`motion_speed: 0.10`，`max_sample_gap: 0.3`。
- `max_transition_delta: 2.0`，`motion.max_velocity: 0.25`，`max_acceleration: 0.5`。

Normal checkpoint 服务需已启用现有 Progress Monitor。若服务此前已启用该功能，
只重启Demo/Monitor即可，本次无需重载Qwen或VLA权重。

```bash
python kuavo_deploy/src/scripts/script_skill_demo.py \
  --config configs/deploy/deploy_lingbot_package.yaml --preflight
```

实际运行仍使用原eval.py菜单9，由操作者启动。

`outputs/skill_demo/<会话>/`：

- `vlm_activation.json`：本轮VLM启停许可、generation、最早允许的图像时间和lease。
- `decisions.jsonl`：`WAITING_FOR_A2`、`A2_OBSERVED_VLM_ENABLED`、
  `WAITING_FOR_POST_A2_VLM`、`POST_A2_VLM_READY`。
- `anchor_pair_selected`：左右臂分别的源时间和目标；`ANCHOR_ROLLBACK`及
  `NORMAL_ANCHOR_ALIGNMENT`标明`direct_interpolation`。
- `anchor_arm_already_stationary`：该臂未移动；`anchor_motion`记录插值和到位反馈。
- Monitor 的 `sample_skipped: waiting_for_a2` 不代表相机故障。

## 离线验证

```bash
/home/kuavo/miniforge3/envs/qwen35/bin/python -m unittest \
  kuavo_deploy.utils.test_a2_gate kuavo_deploy.utils.test_task_anchor \
  vlm_test.test_activation_gate vlm_test.test_multiskill_controller -q
```

使用假时间、反馈和服务检查A2前不触发任一恢复、每轮重新门控、A2前结果仅记录、旧帧拒绝、
左右臂不同锚点、每臂只调用一次目标插值、未动手臂保持、持物拒绝和Normal接续检查。

固定示教初始姿态baseline及命令行切换见 [15_RECOVERY_BAG_INITIAL_BASELINE.md](15_RECOVERY_BAG_INITIAL_BASELINE.md)。该模式不使用Progress Monitor或历史anchor；默认仍为anchor版。

2026-11-12 插值更新：anchor与bag_initial共用的关节插值速度上限改为0.35rad/s，加速度上限0.7rad/s²，到位误差仍为0.04rad。VLM结果过期时中断当前轨迹、不再提交轨迹命令，最多等待monitor_recovery_timeout（当前15秒）取得有效新结果；期间仍检查关节/夹爪反馈、停止和暂停信号。恢复后丢弃旧轨迹，从当前实测姿态重新规划到原目标，不续播旧轨迹点。持续过期则退出；暂停、反馈错误、夹爪闭合或停止不会作为VLM抖动自动重试。日志motion_waiting_for_vlm及motion_replanning_after_vlm含anchor/bag_initial和手臂上下文。插值后的场景复核保持不变。

2026-11-12 插值监控更新：仅插值过程中，使用task_anchor.motion_vlm_loss_timeout=3秒的“有效判断接收更新间隔”作为中断条件，不再因单个判断超过1.5秒立即重规划。Normal/Recovery推理、投票及插值后场景复核仍执行原1.5秒结果有效期，过期标签不用于切换。超过3秒无有效更新时停止轨迹命令，最多等15秒取得新鲜结果后从实测位置重新规划。整个单臂移动及重试期间，另一臂保持本次移动开始时的固定目标，漂移超容差则退出，不更新保持目标追随漂移。相机、关节及夹爪反馈新鲜度检查保持严格。

2026-11-12 最新实现：multi增加示教撤离姿态与0.5秒稳定完成门控，切换插值改为双臂同步（包含anchor返回）。详细规则、参考图片和日志见 [16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md](16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md)，取代此前逐臂说明。

## 2026-11-12：切换保持与插值入口连续性

停止Normal后，在停稳、VLM复核和入口准备的控制器轮询期间，重复发送最后实际发送的14关节目标，仍通过SafetySupervisor；不以新实测姿态重置保持目标。暂停或停止时不发送该保持命令。
单臂和双臂插值从最后发送目标开始，第0条指令与之相同；与实测姿态的最大误差超过现有hold tolerance时拒绝运动。无历史发送目标时才使用实测姿态。
这消除了插值入口主动将目标跳到偏低实测姿态的情况；尚未进行真机验证，也不声称解决底层控制或模型动作抖动。
