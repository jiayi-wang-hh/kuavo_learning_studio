# 16. Multi撤离完成与双臂同步插值

## Multi五秒窗口退出（当前）

1. 左夹爪必须完成本次有效闭合→开启，当前仍张开。
2. VLM使用松手后的新帧，连续3次normal后开始5秒窗口；`multi_exit_delay_seconds: 5.0`可配置。
3. 窗口内继续使用multi checkpoint动作，不要求回到任何指定撤离姿态。
4. 新抓取或有效异常结果重置窗口；短暂VLM采样间隙不会每秒重置窗口，但窗口结束必须有新鲜稳定normal。
5. 满5秒后停止multi、清缓存、停稳，再用新帧连续确认normal与张手状态，通过才交回Normal。异常未消除则不会仅因计时到期强行成功退出。
6. 不执行撤离补全插值。multi在anchor版退出时也跳过锚点返回及对应P2a/P3接续检查，Normal从当前实际观测重新推理。front/right的入口和退出流程不变。

日志`multi_exit_grace_started`、`multi_exit_grace_elapsed`记录窗口，最终`completion_source: timed_grace`明确它是时间窗口退出，不是示教终点完成或控制器补全。Recovery的180秒总时限保留。

历史的`multi_completion`配置已关闭，四个示教结束参考及30条轨迹尾部统计、参考图片保留审计，不再作为当前退出判据。

## 双臂同步插值

实际Demo入口统一调用14关节同步插值：

- bag_initial：双臂同步到固定bag首条关节姿态。
- anchor进入：仍独立选择左右历史锚点，两目标组合为14关节同时插值。
- front/right的anchor退出：双臂同步返回保存的接续姿态；multi五秒窗口退出不做返回插值。

左右臂使用同一五次插值进度、共同结束时间，时长按两臂最严格的速度/加速度需求计算。默认上限0.35rad/s、0.7rad/s²，指令经过原SafetySupervisor，不发夹爪命令。双夹爪必须张开；关节限位、位移上限、源反馈新鲜度、共同到位稳定检查保持。不同于原逐臂方式，不再有另一臂等待的阶段。

插值中3秒无有效VLM更新才暂停；最多等15秒恢复新鲜结果后，双臂共同从实测姿态重新规划。不使用过期结果切换skill；推理和投票仍用1.5秒有效期。日志为`paired_motion_started/command/arrived`，不再用左右颠倒的单臂内部事件描述同步路径。

此实现是关节空间同步插值，不保证末端直线、先抬高或碰撞规划。未运行实机。

2026-11-12 入口张手更新：确认需要Recovery且Normal已停稳后，若任一夹爪闭合，主动通过现有手部控制接口将双手设为张开，不发送新的臂动作。最多等待5秒，要求双手反馈≤0.15稳定0.3秒；失败、反馈过期、手臂漂移超过0.10rad、暂停或停止均中止。张开后再次用新帧复核场景，若变为normal则取消Recovery，若改类则重选。然后才开始同步插值。pre_recovery_release可关闭该行为；Recovery自己的有效夹爪周期从实际Skill开始后重新计算，入口张手不计作完成。

2026-11-12 最新切换投票：right要求最近5次有效、不同输入帧中至少3次为right（须已有5票，最新结果仍须新鲜）；front/multi保留连续3次。窗口在reset、无效结果、观测epoch变化或相邻有效帧间隔超过2.5秒时清空。右侧窗口内旧票是采样历史，不能作为单独当前状态；触发仍要求最新有效结果在1.5秒内。推理返回后的动作提交检查也使用同一触发规则。

取消入口插值前的第二轮VLM分类：原始触发后停止Normal、停稳、必要时主动张手，直接执行对应入口插值；不再运行VERIFY_SWITCH或张手后的分类等待。关节/夹爪反馈、停稳、停止/暂停、插值更新监控等检查保持；插值结束仍清空旧票、用新帧复核并允许取消或改选。入口日志entry_precheck_skipped记录此规则。right插值后复核也使用3/5；Recovery退出的normal判断仍要求连续3次，不因right窗口放宽。multi Prompt和五秒退出流程不变。

2026-11-12 入口决定锁定：front/multi/right在原始投票触发时锁定本次Skill；取消插值后的分类复核、入口改选和normal取消分支。停稳、必要时张手、插值及实测到位后直接进入RECOVERING。VLM继续运行，但入口期间的normal或其他类别不会取消已选Skill；3秒无有效更新暂停轨迹、反馈限位等健康检查仍保留。开始Recovery时清空旧票，新结果才用于后续退出/交接；夹爪有效周期、multi五秒窗口及退出停稳复核不变。日志recovery_entry_locked和entry_postcheck_skipped记录决策。

2026-11-12 同步插值调度更新：使用单调时钟，以前一次发送起点+周期为下一次最早发送时刻，先完成反馈/规划，再只等待剩余时间。不固定叠加10ms，不跳过点，也不因超时突发追赶；发送或检查慢时允许轨迹延长。发送前再次检查停止/暂停/VLM。普通paired_motion_command日志降为约10Hz（首末点必记），控制点仍逐点发送。paired_motion_trajectory_finished记录planned_seconds和command_seconds；paired_motion_arrived另记录arrival_wait_seconds和total_seconds。共享插值上限改为0.40rad/s、0.8rad/s²，其余到位容差及稳定等待不变。实际总时间仍包括反馈到位等待，不保证等于规划时间。

最新投票更新：multi与right均改为最近5次有效不同帧中至少3次命中（须有5票，最新结果仍新鲜）；front保持连续3次。无效、过期、间隙、重复帧和重置的原规则不变。multi的有效夹爪周期、normal连续3次与五秒退出窗口不变。

最新调整：multi/right触发均为最近3个有效不同输入帧中至少2次命中，需有完整3票；front仍连续3次。最新结果有效期、窗口重置规则和所有退出条件不变。此项取代此前5选3。

## Multi 成功后返回本次进入姿态（2026-11-12）

`configs/deploy/lingbot_skill_demo.yaml` 的 `multi_return_to_entry: true` 启用此流程，同时适用于 bag_initial 和 anchor 入口。入口到位并静止后读取实际双臂关节反馈，保存为本次 multi 返回目标，不使用旧 Normal 历史姿态。

顺序：有效左夹爪闭合→开启、稳定 normal → 五秒窗口 → 停止 Recovery 并完成停后场景复核 → `MULTI_RETURN_TO_ENTRY` → 双臂同步关节插值并确认到位 → `MULTI_ENTRY_RETURNED` → 清空缓存并恢复 Normal。返回失败时停止，不启动 Normal。front/right 退出流程不变。

返回复用 paired_motion 的速度、加速度、关节范围、最大位移、双手张开、反馈新鲜度、到位确认，以及现有安全控制接口和 VLM 失联暂停机制。它没有供料区或黄色平台的障碍几何检查，不能保证桌面避碰。五秒是成功后的窗口，不包含停后复核和返回插值时间。

审计事件 `multi_entry_pose_saved` 保存实测目标；上述两条状态记录返回开始及完成。关闭配置恢复不返回姿态的旧流程；task_anchor.enabled 必须保持 true 以提供运动基础设施，但 bag_initial 不因此启用 Progress Monitor。

验证：45 项控制器流程、配置、双臂插值及监控恢复离线测试通过；未运行机器人。控制器测试校验五秒窗口、停后返回顺序与本次实测目标一致。
