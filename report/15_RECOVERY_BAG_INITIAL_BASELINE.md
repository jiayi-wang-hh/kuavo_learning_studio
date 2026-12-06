# 15. 固定示教初始姿态 baseline

> 2026-11-12 当前规则更新：anchor 和 bag_initial 均取消 Normal 的 A2／左夹爪周期授权门控。从启动开始，新鲜场景结果即可投票；仍需连续3次同类异常、停稳复核。Recovery成功退出所需的对应夹爪有效闭合→开启保持不变。下文涉及旧A2或松手授权的说明均已被本条取代。anchor入口仍要求历史锚点及当前双手张开，早期缺锚点会停止。

与历史 anchor 版共用 Normal/Recovery checkpoint、单帧 Qwen、投票、SafetySupervisor 和有效夹爪周期退出规则。

## 切换配置

在 `configs/deploy/lingbot_skill_demo.yaml` 设置：

```yaml
recovery_entry_mode: anchor      # 历史锚点版（默认）
# recovery_entry_mode: bag_initial  # 固定示教初始姿态 baseline
```

菜单9沿用该配置。也可以直接通过命令行覆盖：

```bash
python kuavo_deploy/src/scripts/script_skill_demo.py \
  --config configs/deploy/deploy_lingbot_package.yaml \
  --recovery-entry-mode bag_initial --preflight

# 实际执行由操作者启动；不加 --execute 只进行检查。
python kuavo_deploy/src/scripts/script_skill_demo.py \
  --config configs/deploy/deploy_lingbot_package.yaml \
  --recovery-entry-mode bag_initial --execute
```

若希望常驻 VLA 服务也完全不加载 Progress Monitor，启动服务时使用：

```bash
python -m vlm_test.skill_service --recovery-entry-mode bag_initial
```

Qwen服务照常运行。已有带Probe服务可以用于baseline，但baseline不请求进度metadata、不读进度日志、不使用Probe预测；若要关闭服务内部Probe，需要由操作者重启该服务。切回anchor版需要带Progress Monitor的Normal服务。

## baseline 逻辑

1. Qwen持续判断。无需Progress Monitor；左夹爪完成一次有效闭合→开启后授权投票，初始张手不授权。此条件是放置阶段代理，不能证明语义A2，也不使用P2阶段证据。anchor版仍使用原A2代理。
2. 连续3次同类异常后停止Normal、停稳并使用新帧复核。
3. 从对应的固定bag读取第一条实测`sensorsData`，按当前部署关节slice取双臂14关节（弧度）。不播放bag轨迹，不使用历史anchor。
4. 当前双夹爪必须张开；逐臂做有速度、加速度约束的五次关节插值，另一臂保持。multi/front先左后右，right先右后左。
5. 实测到位、停稳后重新确认场景，才启动对应Recovery推理。场景改类则按现有重选机制处理。
6. 三类Recovery均须对应夹爪完成有效闭合→开启：front/multi左手、right右手；并通过新帧场景复核。Qwen提前normal不能跳过夹爪周期。
7. 完成后Normal从当前真实观测重新推理；不返回历史锚点，不检查P2a/P3接续。这是与anchor版有意保留的baseline差异。

这里使用示教的关节姿态，直接做关节插值，没有新增Cartesian IK求解。首帧指的是第一条实测关节消息，不是相机第一帧。目标文件、时间戳、slice、关节值均记录在本轮日志。

## 固定参考bag

三者均非各目录按名称排序的第一个文件。已离线读取首条实测消息，确认14关节值有限且在当前部署关节限位内。

| Skill | 固定bag文件名 |
|---|---|
| front | `package_below_target_zone/vr_record_2026-10-22-12-14-30.bag` |
| multi | `two_packages/vr_record_2026-11-06-14-06-44.bag` |
| right | `package_on_right_side/vr_record_2026-11-06-14-43-25.bag` |

路径根目录：`/media/data/training_data/task3_package_pick_and_place_failure`。`recovery_initial_bags`必须填写具体bag路径，不接受目录，避免启动时隐式换参考。

## 运动与验证

复用`task_anchor.motion`的运动参数：默认100Hz，速度上限0.25rad/s，加速度上限0.5rad/s²，实测到位误差0.04rad。轨迹时间会按目标距离增加。`max_transition_delta`限制单关节整体位移；超限、夹爪闭合、反馈过期、VLM过期、暂停或到位超时均停止，不强行继续。以上约束不等于碰撞规划；固定示教姿态在当前包裹布局下的效果仍需实机验证。

日志仍在`outputs/skill_demo/<本轮>/decisions.jsonl`：

- `bag_initial_reference`：本轮固定来源与目标。
- `LEFT_RELEASE_SWITCH_ENABLED`：baseline的有效松手授权。
- `BAG_INITIAL_PREPOSITIONING` / `BAG_INITIAL_READY`：插值开始/实测到位。
- `RECOVERING` / `recovery_gripper_stage` / `NORMAL_RESUMED`：执行和退出证据。

离线测试使用模拟反馈与发送器；没有启动ROS、模型或机器人。

常驻skill_service及Demo自行启动VLA服务时，均按Normal→front→multi→right逐个加载。前一个metadata校验通过并记录server_ready后，才启动下一个。startup_timeout（默认900秒）按每个模型单独计时；失败、超时或取消时不启动后续模型。该改动在下一次服务启动时生效，不自动重启当前服务。

2026-11-12 插值更新：anchor与bag_initial共用的关节插值速度上限改为0.35rad/s，加速度上限0.7rad/s²，到位误差仍为0.04rad。VLM结果过期时中断当前轨迹、不再提交轨迹命令，最多等待monitor_recovery_timeout（当前15秒）取得有效新结果；期间仍检查关节/夹爪反馈、停止和暂停信号。恢复后丢弃旧轨迹，从当前实测姿态重新规划到原目标，不续播旧轨迹点。持续过期则退出；暂停、反馈错误、夹爪闭合或停止不会作为VLM抖动自动重试。日志motion_waiting_for_vlm及motion_replanning_after_vlm含anchor/bag_initial和手臂上下文。插值后的场景复核保持不变。

2026-11-12 插值监控更新：仅插值过程中，使用task_anchor.motion_vlm_loss_timeout=3秒的“有效判断接收更新间隔”作为中断条件，不再因单个判断超过1.5秒立即重规划。Normal/Recovery推理、投票及插值后场景复核仍执行原1.5秒结果有效期，过期标签不用于切换。超过3秒无有效更新时停止轨迹命令，最多等15秒取得新鲜结果后从实测位置重新规划。整个单臂移动及重试期间，另一臂保持本次移动开始时的固定目标，漂移超容差则退出，不更新保持目标追随漂移。相机、关节及夹爪反馈新鲜度检查保持严格。

baseline最终双臂联合到位容差使用task_anchor.bag_initial_final_tolerance=0.06rad；逐臂插值到位仍为0.04rad。bag_initial_final_feedback记录双臂实测、目标、误差和最差关节，超限错误含具体数值。该参数不影响anchor版或VLM阈值。

2026-11-12 最新实现：multi增加示教撤离姿态与0.5秒稳定完成门控，切换插值改为双臂同步（包含anchor返回）。详细规则、参考图片和日志见 [16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md](16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md)，取代此前逐臂说明。

2026-11-12 入口张手更新：确认需要Recovery且Normal已停稳后，若任一夹爪闭合，主动通过现有手部控制接口将双手设为张开，不发送新的臂动作。最多等待5秒，要求双手反馈≤0.15稳定0.3秒；失败、反馈过期、手臂漂移超过0.10rad、暂停或停止均中止。张开后再次用新帧复核场景，若变为normal则取消Recovery，若改类则重选。然后才开始同步插值。pre_recovery_release可关闭该行为；Recovery自己的有效夹爪周期从实际Skill开始后重新计算，入口张手不计作完成。

Multi退出更新：有效松手且场景稳定normal后，最多给模型5秒自主撤离；未到位则重新停稳复核，由控制器插值到最近的已核查撤离参考，右臂保持当前姿态。到位与稳定、新帧normal复核均通过才返回Normal。日志completion_source=controller_assisted区分外部补全，详见report16。

Multi最新退出规则取代此前撤离姿态及控制器补全：有效闭合→开启且连续3次normal后，继续multi 5秒，再停止、停稳复核normal后切回Normal；不匹配末尾姿态，不做补全或multi退出锚点插值。新闭合或明确异常重置窗口。日志multi_exit_grace_started/elapsed，completion_source=timed_grace。

2026-11-12 最新切换投票：right要求最近5次有效、不同输入帧中至少3次为right（须已有5票，最新结果仍须新鲜）；front/multi保留连续3次。窗口在reset、无效结果、观测epoch变化或相邻有效帧间隔超过2.5秒时清空。右侧窗口内旧票是采样历史，不能作为单独当前状态；触发仍要求最新有效结果在1.5秒内。推理返回后的动作提交检查也使用同一触发规则。

取消入口插值前的第二轮VLM分类：原始触发后停止Normal、停稳、必要时主动张手，直接执行对应入口插值；不再运行VERIFY_SWITCH或张手后的分类等待。关节/夹爪反馈、停稳、停止/暂停、插值更新监控等检查保持；插值结束仍清空旧票、用新帧复核并允许取消或改选。入口日志entry_precheck_skipped记录此规则。right插值后复核也使用3/5；Recovery退出的normal判断仍要求连续3次，不因right窗口放宽。multi Prompt和五秒退出流程不变。

2026-11-12 入口决定锁定：front/multi/right在原始投票触发时锁定本次Skill；取消插值后的分类复核、入口改选和normal取消分支。停稳、必要时张手、插值及实测到位后直接进入RECOVERING。VLM继续运行，但入口期间的normal或其他类别不会取消已选Skill；3秒无有效更新暂停轨迹、反馈限位等健康检查仍保留。开始Recovery时清空旧票，新结果才用于后续退出/交接；夹爪有效周期、multi五秒窗口及退出停稳复核不变。日志recovery_entry_locked和entry_postcheck_skipped记录决策。

2026-11-12 同步插值调度更新：使用单调时钟，以前一次发送起点+周期为下一次最早发送时刻，先完成反馈/规划，再只等待剩余时间。不固定叠加10ms，不跳过点，也不因超时突发追赶；发送或检查慢时允许轨迹延长。发送前再次检查停止/暂停/VLM。普通paired_motion_command日志降为约10Hz（首末点必记），控制点仍逐点发送。paired_motion_trajectory_finished记录planned_seconds和command_seconds；paired_motion_arrived另记录arrival_wait_seconds和total_seconds。共享插值上限改为0.40rad/s、0.8rad/s²，其余到位容差及稳定等待不变。实际总时间仍包括反馈到位等待，不保证等于规划时间。

当前Prompt为package_three_recoveries_main_body_support_v10.json：right主体位于右侧白桌面即可，允许角/边缘仍搭在黄色平台上或包裹靠着平台侧面；主体仍在黄色平台顶部、只有边角悬出为normal。取代v9完全离开平台顶部的条件；front、multi、投票及控制流程不变，v9保留。未运行模型准确率评估。
