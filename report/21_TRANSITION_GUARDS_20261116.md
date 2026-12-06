# 2026-11-16：切换确认、multi抓放保护与无抓取取消

> 当前行为以文末“取消入口复核”修订为准；前文入口复核方案仅为历史记录。

本次仅修改控制器的过渡判据与日志，没有改动checkpoint、Prompt、Recovery入口或multi接续姿态，也没有启动模型、ROS节点或真机。

## 周五与今天的对照

对现存的 `20261113T132939_485729Z`（本地14:29）与 `20261116T103236_439527Z`（本地11:32）比较：settings.json解析后的内容完全相同；Monitor session.json中保存的Prompt对象SHA256同为 `124a0d27f8bb83e61bb98adb556870d06b9fc1eb7d04c679ab5cf7960b7ab4b0`；Qwen路径和BF16精度相同，配置中的各checkpoint路径相同。旧记录没有源码指纹，因此不能证明两个时刻执行代码绝对相同或checkpoint文件内容未变。周五这轮主要front，今天问题集中于multi，也不是相同任务输入的受控对照。

今天11:17轮的multi执行约75秒、643条动作，夹爪命令最大0.192，没有有效闭合。入场后场景已经是front，随后normal，却仍锁定执行multi。11:20轮7次multi启动、6次通过程序退出判据，最终600秒总时限；多次有人工干预，不能算自主成功。11:32轮首次multi抓放3轮才退出，后两次存在正常单件操作被multi打断的可疑触发。

## 新行为

### 1. Multi只使用双手张开后的新源帧

Normal阶段同时检查真实归一化夹爪反馈与上一个已提交动作：两手都≤release_threshold并持续0.5秒后，才允许其后拍摄的帧计入multi投票。闭合命令、闭合反馈、反馈时间倒退或间隔过大均重置窗口。原始VLM预测仍记录，不直接改写为normal。

原multi“最近3次中2次”计算方式保留，但旧抓取/搬运阶段的票不能跨过张手边界触发。等待期间Normal仍在执行自己的抓放；不会因为这一条multi候选就主动张手。这也可能延迟真实multi的切换，应在新日志检查 `multi_switch_deferred`。它不是对包裹数量的额外视觉认证，不能保证消除所有系统性误判。

### 2. 停后、入场后分别确认场景

停止Normal并静止后，清空旧票，等待采集时间晚于本次确认边界的连续3个稳定结果；入口插值并静止后再做一次。当前所有类别在这个停后确认阶段均需连续3次（原Normal运行时的multi/right 2of3触发规则不变）。默认每阶段最多12秒。

- 变为normal：取消尝试，清空缓存，用最新观测恢复Normal；不运行Recovery，不执行multi成功退出插值，不计成功。
- 变成另一种失败：重新选择对应入口，最多允许2次入场后改选，持续变化则停止。
- 仍为原失败：启动其Recovery。
- 无新鲜稳定结果：停止，不把缺失/失败当normal。

这恢复了此前被取消的入场前后复核，是本次用户授权修复的一部分。每阶段通常需要约数秒，切换延迟会增加，换取不盲目执行过期目标。

### 3. 无有效抓取保护

对当前Recovery从未确认过有效抓取的阶段，从首个实际提交动作开始计时，不包含模型启动、入口插值、显式人工暂停和VLM失联等待：

- 15秒以后，若仍未有效抓取、双手及命令都张开，且稳定场景不再是当前失败，停止动作、静止并用新帧再次确认。normal则取消并返回Normal；其他失败则取消当前尝试并走新Skill入口。二次确认仍为原失败则继续，直到超时上限。
- 30秒仍未有效抓取：停止，不再空跑到180秒。不会主动松开疑似持物的手，也不伪造成功。
- 已观察到有效抓取后，不使用该取消机制；既有Recovery超时和有效闭合→开启成功退出要求保留。

时钟仍包含实际运行中的推理/执行耗时；慢推理不能无限延长运行。完整Recovery的既有180秒超时未改。

## 配置与审计

`configs/deploy/lingbot_skill_demo.yaml` 新增：

```yaml
transition_safety:
  enabled: true
  scene_timeout: 12.0
  max_entry_reselections: 2
  multi_open_stable_seconds: 0.5
  cancel_no_target_after_seconds: 15.0
  no_grasp_timeout_seconds: 30.0
```

日志新增 `runtime_source_hashes`（控制器/相关工具/Prompt文件SHA256，后续可以核对源码漂移）、`multi_switch_deferred`、`VERIFY_TRANSITION_SCENE`、`transition_scene_confirmed`、`entry_reselected`、`RECOVERY_CANCELLED`。取消事件明确 `success:false`；实际进入Recovery的尝试仍消耗attempt预算，入口阶段取消不算一次Recovery执行。

成功路径不变：必须当前尝试有效闭合→开启并通过场景确认；multi成功三秒窗口、停后复核、同步插值到Normal早期右手approach姿态后继续Normal。

关闭transition_safety.enabled可做旧逻辑对照，但会重新允许锁定旧触发及长时间无抓取运行。

## 验证

85项离线测试通过，覆盖：张手后的源帧边界、闭合命令/反馈及时间间断重置、停后新帧、无抓取取消与超时、夹持时不取消、入场后normal不提交Recovery动作、入场后改类仅执行新Skill、取消不算成功，以及正常multi的成功退出和接续回归。preflight通过（无模型、无ROS、无动作），语法和diff空白检查通过。

没有实机或VLM新推理结果，不宣称准确率/成功率已提升。常驻模型无需因本次控制器修改重载，退出旧Demo后从eval.py重新选择9生效。

## 同日修正：推理轮询间隔不等于反馈中断

在20261116T105408_501066Z最后几次multi被拦截的记录中，12:03:01～03、12:03:24～26的已记录夹爪反馈与命令均为张开；正常25步chunk边界的VLA调用却反复产生约0.52～0.77秒的控制器轮询间隔。初版MultiOpenGate错误地把轮询间隔大于0.5秒当作传感器断流，反复重置张手授权，造成误拦截。这是新增保护的实现缺陷。

已改为在锁内读取ROS gripper缓存的时间戳和连续反馈历史，用真实传感器流确认张开窗口。推理调用期间回调仍连续收帧时保留授权；历史中确有闭合、真实传感器时间间断或当前反馈过期时仍重置/拒绝。首个张手命令的观测时刻仍保守计时，不用早于命令的旧开手反馈回填授权。

没有放宽0.5秒反馈新鲜度，也未取消停后/入场后复核或改写multi投票。multi_switch_deferred现在额外保存实测双手反馈、命令和gate.open_since/not_before_ros/post_open_vote_count，后续可区分夹持、张手等待与新票不足。

另有12:00:10的multi属于停后复核得到normal而取消，与最后几次门控误重置是不同原因。

新增3项回归：0.7秒推理间隔但传感器历史连续时不重置；间隔中真实夹爪闭合时重置；真实反馈断流仍拒绝。全部88项离线测试及preflight通过，未运行模型或真机。退出旧Demo，重新选择9生效；模型服务无需重载。


## 同日修订：取消入口复核，锁定触发 Skill

根据 20261116T111216_102014Z 的图片与日志，入口后仍存在两包裹时 VLM 连续输出 normal，导致 multi 被错误取消。按用户要求，现已移除所有 Recovery 的 before_entry / after_entry 场景复核和入口改选循环。

有效投票触发后，停止 Normal 并锁定相应 Recovery；完成原有入口动作和实测到位检查后直接开始该 Skill 推理。插值期间 Monitor 继续记录，normal 或其他类别不会撤销/改选本次入口。日志保留 recovery_entry_locked，并明确记录 entry_precheck_skipped / entry_postcheck_skipped。删除配置中的无效 max_entry_reselections。

保留 multi 张手及新源帧门控、运动安全检查、反馈新鲜度、暂停/停止、Recovery 执行期间无抓取保护（其中 scene_timeout 仍用于 no_grasp_recheck）、有效夹爪周期和成功退出检查。取消入口复核不代表强制运行至超时，也不允许无抓取直接判成功。未运行模型或真机。


## multi 退出锁定：normal 最近三次中两次

有效抓放完成并松手后，最近三个不同的新鲜源帧中两次 normal 即锁定退出。抓放阶段变化会清空旧投票，故不使用松手前的 normal。三秒撤离窗口不因 normal/right/multi 跳变重置；窗口内双夹爪命令固定张开，禁止重新抓取，手臂仍按 Recovery 策略及原有运动限制撤离。真实重新闭合反馈会撤销窗口，重新等待松手。

三秒结束、有效抓放及张手反馈满足后，停止 Recovery，执行现有 multi 返回 Normal approach 姿态插值，再恢复 Normal；不再要求另一轮 VLM normal 复核。front/right 退出逻辑不变。VLM/传感器过期仍按已有暂停等待、安全检查处理，不将无效结果作为当前状态。
