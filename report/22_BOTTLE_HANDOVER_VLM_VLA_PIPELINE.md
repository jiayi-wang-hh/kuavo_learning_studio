# Bottle Handover：Normal + Fallen Recovery

> 当前Recovery使用60 epoch（global_step_24060）合并HF权重、horizon16。2026-11-25入口已改为30条示教的人工接触前窗口所拟合的双臂关节分布，生成5个候选，按当前单张RGB投影及高度选择；右手闭合先张开并确认反馈。入口运动和最终到位容差均0.08rad，首段策略接管增加≤0.025rad/指令的小步过渡及夹爪保持。退出仍为“两次有效抓取＋右手胸前视觉或结束段姿态”，再同步插值至原Normal接续姿态。当前操作细节见[报告25](25_HANDOVER_DYNAMIC_ENTRY.md)。下文保留历史过程，以文末最新修订为准。

2026-11-16。复用 `kuavo_deploy/eval.py` 菜单9和 `script_skill_demo.py`，只通过部署配置选择任务。此版本仅完成离线实现与验证，没有启动新模型、ROS节点或机器人，没有重启正在运行的 Package 服务。

## 独立配置

- 部署：`configs/deploy/deploy_lingbot_handover.yaml`
- Demo：`configs/deploy/lingbot_handover_demo.yaml`（部署文件顶层 `skill_demo_config` 指向它）
- 模型：`configs/server/lingbot_handover_skills.yaml`
- VLM：`vlm_test/prompts/bottle_handover_fallen_v2.json`
- 当前入口：`visual_precontact`，候选库 `configs/deploy/precontact_entry/handover_fallen.json`。
- Normal服务5577，Fallen服务5578，Qwen服务5562；manifest `outputs/handover_skill_servers/current.json`。
- Demo日志 `outputs/handover_skill_demo/<UTC时间>/decisions.jsonl`；该目录内 monitor 保存逐帧图像、时间戳、原始输出及推理时延。checkpoint服务日志见 manifest 的 logs 路径，位于 `outputs/handover_skill_servers/`。

Package 保持原默认配置、端口和 manifest；没有改 Package YAML 或 Prompt。共享脚本新增分支只对 Handover 配置启用。两个机器人控制 Demo 不应同时运行；独立端口不代表允许双控制器同时发动作。

## 数据和模型

Normal checkpoint：`/media/data/jiayi/outputs/kuavo_lingbotvla/task4_bottle_handover_lora/vlm_action_bs16_ga1_vs8/checkpoints/global_step_39285/hf_ckpt`

Recovery当前部署checkpoint：`/home/kuavo/jiayi/kuavo_learning_studio/outputs/checkpoint_exports/handover_fallen_epoch60_step24060/hf_ckpt`。来源为原训练run的 `checkpoints/global_step_24060`，训练loss日志确认是60 epoch；现存60/90/120/150 epoch中最接近用户要求的50左右。原120 epoch（48120）、另一训练run的38100及其合并部署版均保留，不覆盖。

分别读取各自 checkpoint 的 `lingbotvla_cli.yaml`。数据集 `meta/tasks.parquet` 的实际文本为：

- Normal：`Pick up the bottle with right hand, hand it over to left hand, then put it in the basket.`
- Recovery（48120对应数据）：`Drag the lying down bottle to the right position and pick it up with right hand.`

分别使用 `assets/norm_stats/kuavo_task4_bottle_handover.json` 和 `assets/norm_stats/task4_bottle_handover_failure/task4_right_hand_drag_and_pick.json`，不复用 Package norm。Normal execution_horizon=25，Recovery fallen=16；训练chunk仍为50。两服务bf16（use_fp32=false），10次denoising。

`go_bag_path`：`/home/kuavo/yuanmeng/start_bag/bottle_handover_start_1.bag`。沿用现有 `bottle_pick` SafetySupervisor 限制；入口运动到位容差已调整为0.08 rad，未改SafetySupervisor控制阈值，也不宣称已有桌面/瓶体避障。

## VLM 与切换

Qwen3.5-9B BF16，复用同一 ROS Camera Subscriber，单帧最新RGB，约1Hz异步识别；相机话题从部署配置读取，启动后记录真实图像 header。保留原新鲜度和推理失败处理，不将无效结果当normal。

输出严格为 `normal` 或 `fallen`，已用本地实际 tokenizer 验证各为一个token。`recovery` 本身是两个token，因此不用这个词作模型输出。

- fallen：初始右手取瓶工作区内，瓶子倒在白桌面上、没有被机器人可靠托持，需要拖拽并重新抓起。
- normal：瓶子站立；任一机器人手明确抓住并托持的瓶子（允许倾斜/横放）；交接中的瓶子；放入篮子的瓶子；没有明确倒瓶的空工作区。
- 不把手臂、机器人手或操作者识别成瓶子。遮挡不单独构成倒瓶或成功抓取证据。

Normal期间最近3个不同的新鲜源帧中至少2个 fallen 触发停止Normal并锁定Recovery。入口前后不再用normal取消本次已确认的触发。Normal只清空模型动作队列；不重置机器人。

## 入口和 EEF 保持

> 下面30%～50%的frame21选择为历史版本；当前配置采用文末2026-11-17全局集中入口episode20/frame17。EEF保持及闭手入口规则不变。

读取 Recovery 所有30个episode，按右臂运动起点到夹爪开始闭合之间的累计关节弧长取30%～50%的张手窗口。28个episode共189帧有效；episode9/10因初始手未张开而排除。等episode权重形成14关节中心，取最邻近真实测量帧：episode11，frame21，2.1s，phase0.4183，离中心L2距离0.3421rad。

两模态筛查提示差异（BIC增益41.1，14/14），因此这是全局中心基线，不是唯一最优入口。已离线查看28个窗口中间头相机帧、所选帧及其起止画面；证据在 `report/assets/handover/approach_review.jpg`。没有完整逐帧接触标注或实机路径避障验证。

- 双夹爪张开：用现有同步双臂插值和实际到位检查进入该参考姿态。
- 任一夹爪闭合：`closed_hand_entry: current`，记录 `entry_interpolation_skipped`，从当前实测姿态运行Recovery。不会通过开手来满足插值条件，也不绕过现有“张手才插值”的运动检查。
- `preserve_eef_on_switch: true`，`pre_recovery_release.enabled: false`。两个方向切换均不调用机器人/EEF reset，不主动开手。
- 模型缓存 reset 仅清空待执行action和模型transform，不是机器人reset。整个Demo只在初次启动沿用一次env.reset（包含初始EEF初始化），不是每次Skill切换。

Recovery→Normal不插值、不回零、不松手。之后正常模型仍可按学到的交接任务输出夹爪动作；“保持EEF”不是永远禁止模型松手。

## Recovery 退出

示教结束时右手保持闭合并抓起瓶子，因此不能要求“闭合→开启”。Handover专用 `recovery_completion.fallen: held`：

1. 当前尝试先观察到张手基线，再确认有效右夹爪闭合：命令≥0.5、反馈≥0.25，稳定≥0.3秒。
2. 当前右夹爪反馈仍≥0.25；执行至少2秒。
3. 有效抓取后新帧连续3次normal，停止Recovery并静止。
4. 再用停后新帧确认normal和持续夹持，随后清空Normal模型动作缓存并接管。保持手中瓶子，不发送开手指令。

失败始终fallen、无有效抓取或没有新鲜normal证据时不判成功；保留Recovery180秒、停后验证60秒和Demo600秒上限。夹爪闭合不是接触传感器，VLM正常标签也不证明物理抓取成功，需按保存图片人工审计。尚未进行真机准确率/接续成功率验证。

## 启动（当前Package任务结束后）

以下命令在项目根目录执行。不要在Package仍操作机器人时启动Handover Demo；本文命令未由代理执行。

终端A，独立Qwen（也可等Package结束后再启动，避免GPU争用）：

```bash
CUDA_VISIBLE_DEVICES=0 /home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.qwen_service --port 5562 --precision bf16
```

终端B，两个checkpoint常驻服务：

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
python -m vlm_test.skill_service --demo-config configs/deploy/lingbot_handover_demo.yaml --gpu 1
```

Enter保持，q关闭该Handover服务。与Package manifest分离。

终端C：

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
python kuavo_deploy/eval.py
```

输入
 ```bash
configs/deploy/deploy_lingbot_handover.yaml
```
先选10只校验；选9启动。Package依旧输入其原配置，默认Demo行为不变。直接入口也可使用：

```bash
python -m kuavo_deploy.src.scripts.script_skill_demo --config configs/deploy/deploy_lingbot_handover.yaml --preflight
# 真机任务准备好后才执行：
python -m kuavo_deploy.src.scripts.script_skill_demo --config configs/deploy/deploy_lingbot_handover.yaml --execute
```

只观察头相机（不运行VLA、不发动作）：

```bash
/home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.passive_vlm_monitor \
  --deploy-config configs/deploy/deploy_lingbot_handover.yaml --camera-only \
  --prompt vlm_test/prompts/bottle_handover_fallen_v2.json \
  --qwen-service-url http://127.0.0.1:5562 --precision bf16
```

先分别检查直立、桌面倒瓶、手持倾斜、左右交接、篮子内和操作人员遮挡；预测不当作真实标签。闭环验证关注 `RECOVERING fallen`、有效右手grasp、`VERIFY_RECOVERY`、`NORMAL_RESUMED`，以及交回Normal前后夹爪命令/反馈是否维持夹持。

## 离线验证记录

110项离线测试通过（97项配置/控制器/运动与退出回归，13项VLM协议回归）；其中有完整假服务控制器测试验证 fallen Recovery→Normal 保持右手闭合、整个Demo只初始化一次机器人、无强制开手调用，以及闭合入口走current分支。两任务preflight均通过，Package仍解析为normal/front/multi/right和原5557/5558/5559/5561端口。语法与diff空白检查通过。所有测试使用假ROS/假服务或纯文件读取，没有模型推理/服务重启/实际动作。


## 2026-11-17：倒瓶漏检后的入口修订

原v1 Prompt保留；独立配置改用v2，强调瓶身仍在桌面横躺时，机器人手接近、接触、部分遮挡或闭合都不代表已托持抬起。只有看到手托持瓶子离开桌面支撑才按正常持瓶判断；不臆测遮挡背后的抓取。

fallen进入条件改为最近3个不同的新鲜源帧中2次命中；normal退出仍维持原有有效抓取、连续normal和停后确认要求，未改动Package投票。用20261117T144441_281701Z原始投票离线回放，新规则首次可在15:45:04触发；这是旧输出回放，不是v2 Prompt的新模型评测。新Prompt效果仍需实际验证。没有运行模型、重启服务或发送动作。


## 2026-11-17：入口下移到闭合命令之前的晚段

最新20261117T150002_225846Z第一次闭合前的命令FK只从旧入口下降约3.2cm，而所选示教episode11对应接近过程下降约7.3cm；这是模型动作与示教接近距离的差异，不是证明实际TCP与瓶子的精确间隙。

新入口构建器 `kuavo_deploy/utils/handover_entry.py` 读取state和action，以首次右夹爪**命令或反馈**超过0.15的较早者为闭合边界；只取其前累计关节弧长70%～85%且双手命令、反馈均张开的真实测量帧。28/30条有效，共196帧。窗口不使用动作命令已经闭合、反馈尚未到位的滞后帧。

全局最近中心候选episode20/frame17相较旧入口横移约8cm、仅降低约2cm，未采用。为保持原有approach上下文，限定在旧代表episode11的晚段窗口（frame27/28/29）中，选择最接近全部episode等权中心的真实帧：**episode11/frame28，2.8秒，phase0.7861**。首个闭合命令在frame36；选中帧比它早8帧。`selection`记录该约束及旧参考文件hash，不宣称选中帧是全局最近中心点。

相对旧frame21，URDF末端原点FK变化约 `[+0.0060,+0.0198,-0.0469] m`：下降4.69cm，水平变化约2.07cm。左臂使用该真实帧的对应测量值，没有拼接姿态或直接给TCP添加负Z偏移。该FK不是校准抓取TCP，也没有桌面碰撞认证。

已查看28条晚段窗口中间头相机帧，以及旧/新选中帧的头部与双腕相机画面。证据：`report/assets/handover/late_windows_review.jpg`、`late_selected_review.jpg`；新入口图 `entry_late_v2.png`。旧参考和旧图保留以便对照。

复现未审核候选（不会直接覆盖已审核参考）：

```bash
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m kuavo_deploy.utils.handover_entry \
  --dataset /media/data/training_data/task4-a_bottle_handover_failure_lerobot/right_hand_drag_and_pick/lerobot \
  --previous-reference configs/deploy/approach_entry/handover_fallen.json \
  --output /tmp/handover_entry_pending.json
```

64项离线测试、Handover preflight、参考姿态关节限位检查、语法检查通过。新增测试覆盖命令先闭合/反馈滞后、反馈先闭合、初始闭手、非有限动作及无闭合边界。没有运行模型、重启服务或发送机器人动作。

结束旧Handover Demo重新选择9读取新入口，Qwen和checkpoint常驻服务无需重载。夹爪闭合时仍保留EEF并跳过入口插值；该分支不会应用新入口。Package参考和规则不变。固定入口仍不能适配所有倒瓶位置，需要真机核对模型是否继续出现提前闭合。


## 2026-11-17：最终采用所有有效episode分布的集中位置

用户最新要求是用全部episodes的集中位置，不再按前移/高度偏好手选单条轨迹。当前配置已切换到 `handover_fallen_global_center_v4.json`，覆盖v2/v3的当前选择，旧文件保留为历史记录。

全部30条episode统一按抓取前闭合命令边界、70%～85%右臂弧长窗口筛选；episode9/10因初始命令/反馈非张开而排除，28条196帧进入分布。每条episode权重相同，窗口长的episode不会获得更多总权重。计算14关节全局平均值，选距该中心最近的真实测量帧：**episode20/frame17，1.7秒，phase0.7144**。没有使用previous_reference episode约束，没有强制X/Z偏移，也没有选择刚才讨论的episode22。

目标距全局中心L2为0.34062rad，末端原点FK约 `[0.5596,-0.3175,0.1338] m`（base_link）。该固定入口只代表关节姿态集中位置，不是当前瓶子的在线抓取点，也不能证明到瓶子的间隙；分布此前存在多模态迹象，平均中心不等于适合每一种倒瓶布局。

参考审核、关节限位及Handover preflight通过。没有运行模型、服务或机器人。结束旧Demo重选9读取新参考即可，模型无需重载。


## 2026-11-17：两次有效抓取＋视觉或结束段姿态（当前规则）

用户确认示教包含两段：先抓住倒瓶调整并放下，再抓起抬到交接前位置。因此当前尝试必须按序观察：张手基线→第一次有效闭合→有效开启→第二次有效闭合；第二次闭合仍要求命令≥0.5、反馈≥0.25稳定0.3秒，开启命令/反馈≤0.15稳定0.5秒。`RegraspCycle`独立用于fallen，不修改Package旧周期；重复命令、短暂闭合、只有命令而反馈未动、保持闭合的重复轮询均不累加抓取数。只凭legacy `completed_cycles`或`grasp_observed`状态不授权第二次抓取。

第二次有效闭合后，保持实际夹持，并满足以下**任一**证据才开始成功复核及接续Normal：

1. **VLM交接就绪**：独立 `bottle_handover_ready_v1.json` 在相同当前RGB上判断：右手已托持瓶子离桌，举到胸前中央，左手已到接收位置，双手准备交接。严格Y/N；连续3个不同的新鲜源帧Y才成立，第一次/第二次夹爪阶段变化会清空旧帧，不使用第二次闭合前的Y。
2. **示教结束段范围**：全部30条Recovery最后5帧各选最接近右臂中位姿态的真实测量帧，构成30个终点邻域。相对同一参考，右臂每关节偏差≤0.15rad且URDF末端位置距离≤0.05m即可属于范围；不要求到某个唯一中心点。不使用该范围生成任何动作或插值目标。

上述证据是OR关系；第二次有效闭合及实际保持夹持是共同前提。位置证据成立时不再要求倒瓶二分类输出normal；视觉证据成立时不强制进入位置范围。普通normal（例如桌上瓶子直立）不是“交接就绪”。新图像过期/推理错误仍不能伪装成有效视觉Y，保留原监控健康与停止保护。

Handover专用配置：

```yaml
held_required_grasps: 2
held_exit_evidence: any
handover_success_prompt: vlm_test/prompts/bottle_handover_ready_v1.json
held_terminal_pose:
  reference: configs/deploy/handover_terminal_poses.json
  joint_tolerance: 0.15
  position_tolerance: 0.05
```

进入停后复核及交回Normal时再次检查同一共同前提和OR证据，保持EEF；即便普通二分类仍fallen，只要结束段证据合格也交回Normal，不重新进入fallen。任一条件不满足则不提前停止Recovery去等normal。已有180秒Recovery/60秒复核上限保留，超时停止，不强制成功。

监控日志每帧保存 `handover_raw_output`、`handover_ready`、推理时延或 `handover_error`。Demo的 `handover_exit_gate` 约1Hz记录 `confirmed_grasps`、`completed_cycles`、`holding_valid`、`handover_visual_confirmed` 和终点范围距离/关节偏差。这样可区分抓取次数不足、尚未就位和视觉不确认。该辅助判定增加一次同帧Qwen请求，VLM仍与VLA异步；Package没有配置该请求。

30条示教离线重放中28条确认到两次有效闭合；另两条初始夹爪未张开，不能建立两次新抓取证据，不放宽成默认有效。终点邻域、FK和视觉都不能单独证明物理接触/无碰撞，真实效果尚需验证。

112项离线回归测试通过，包括完整假控制器的“位置范围外、视觉就绪授权退出”路径；两任务preflight、语法和diff空白检查通过。没有运行模型、重启服务或发送机器人动作。结束旧Handover Demo重新选9生效，Qwen和checkpoint不用重载。


## 2026-11-17：无入口姿态对照（当前启用）

`configs/deploy/lingbot_handover_demo.yaml` 已设置 `recovery_entry_mode: current`。有效fallen投票后停止Normal、按现有安全检查等待静止，清空模型缓存，从实测失败姿态直接开始fallen checkpoint推理。没有固定入口插值、历史anchor回退、强制松手或EEF/机器人reset。

日志应出现 `entry_interpolation_skipped`（Configured current-pose entry）、`CURRENT_POSE_READY` 和 `RECOVERING fallen`；不应出现 `APPROACH_CENTER_PREPOSITIONING`。现有停止/新鲜度/SafetySupervisor/两次有效抓取/视觉或示教结束段OR退出条件保留。

旧全局集中入口参考仍保留。需要恢复固定入口对照时把该配置改回 `approach_center`，或直接运行时传 `--recovery-entry-mode approach_center`；当前姿态模式也支持相同CLI参数 `--recovery-entry-mode current`。不改变checkpoint及其权重，不需要重载已有Qwen或checkpoint服务。

41项离线控制器/配置/入口回归及Handover preflight通过，包括验证current分支无paired_motion或入口预定位事件、无强制开手，成功后保持夹持接续Normal。仅运行假服务或纯文件校验，没有真实模型推理、服务重启或机器人动作。结束旧Demo重新选9读取新模式。


## 2026-11-17：固定复用同学已记录成功Recovery的候选G（当前默认）

按用户要求，将 `/home/kuavo/yushan/LeTools-Learning/outputs/vlm_recovery_real/20261117/16_09_29/events.jsonl` 中 `entry_visual_choice.choice=G` 的**原始14关节目标**复制为固定Handover入口。核对了该轮 `action_dispatched` 的 `arms_only` 实际请求与目标完全相同，以及后续 `entry_codegen_window.accepted=true` 和 `recovery_completed` 记录。整轮operator_result为interrupted，不把Recovery完成事件说成完整Handover任务成功。

参考：`configs/deploy/approach_entry/handover_fallen_colleague_G.json`，含源日志/统计文件hash、原选择事件、关节顺序、单位、审核target hash。采用双方一致的左7关节→右7关节、radians。当前模型URDF FK与原日志SDK投影数值一致：右末端base坐标约 `[0.49963,-0.28411,0.21282] m`。此高度不是距桌面高度。源入口到位图已复制到 `report/assets/handover/colleague_G_entry.jpg`。

执行仍复用 `approach_center` 模式的固定参考加载、双臂同步插值与实测到位检查；**参考来源是记录的G候选，不是重新算出的均值，也不运行A–H在线选择**。夹爪闭合时仍按现有preserve_eef规则跳过插值、从当前姿态开始，不主动松手。模型、Prompt、两次有效抓取与退出OR条件均不变。只复制姿态，不代表复制瓶子位置、物理抓取能力或同学的pi0.5策略。

对照配置：

| 模式 | eval.py输入的部署配置 |
|---|---|
| 固定G入口（默认） | `configs/deploy/deploy_lingbot_handover.yaml` |
| 无入口，失败处直接开始 | `configs/deploy/deploy_lingbot_handover_current.yaml` |

两配置复用同一套Handover checkpoint服务、端口和manifest，不需重载模型；仅退出旧Demo后选择目标配置和菜单9。两Demo不要同时发动作。也可保留默认部署配置，直接调用脚本时用 `--recovery-entry-mode current` 做无入口对照。

本次没有改同学的仓库，没有模型/ROS/机器人运行，没有停止或重启任何现有服务。参考关节限位及两个模式preflight通过。固定G不能保证当前瓶子摆放一致或运动路径无碰撞；应结合源图检查桌面、瓶子方向与位置再判断效果。


## 2026-11-17：交接视觉Y/N换行解析修正

运行20261117T160155_788961Z中，模型辅助输出77次`N\n`、20次`Y\n`，另2次HTTP409；旧解析只接受精确Y/N，所有带换行的有效判断均被误判无效。这是解析实现缺陷。右手在17:02:41已确认第二次闭合，但辅助视觉分支始终无法成立；结束段位置分支也未通过。

改为仅去掉首尾空白后严格验证Y/N，原始输出原样保存在日志；仍拒绝解释、JSON、markdown、无效输出或推理异常。没改抓取次数、视觉问题或位置阈值。原始记录离线回放，17:03:15已出现抓取门槛后连续三个有效Y；这不是新模型推理或实机成功证明。

结束旧Demo重新选9读取修复后的Monitor，Qwen/checkpoint不需重载。本轮未启动模型、重启服务或发送动作。


## 2026-11-17：右手胸前判断＋同步到Normal左手刚开始移动的姿态

最新用户要求：视觉只判断右手持瓶是否举到胸前，不要求左手已准备接收；视觉或结束段位置分支任一通过，直接双臂插值到Normal中更早的“左手刚开始动”姿态。

### 新视觉问题

`bottle_handover_right_chest_v2.json` 替换原双手就绪问题。右手必须可见地托持瓶子离桌并举至胸前；左手可以仍停在原位。保留连续3个不同新鲜源帧Y、两次有效闭合及其间有效开启、当前实际保持右手夹持。结束段位置证据仍为OR备选，普通normal分类不代替这项成功判断。

### Normal接续目标

从 `/media/data/training_data/task4_bottle_handover_lerobot_v3.0/lerobot` 的全部51条示教筛选：先确认右手已抓住瓶子，再找左臂相对右手抓取时姿态最大关节变化>0.04rad且连续3帧的首次运动起点；只取该起点后前4帧（0～0.3秒），同时要求左手命令/反馈张开、右手命令≥0.5且反馈≥0.25。51条共204帧，每episode等权取14关节中心，再选最近的真实测量帧：**episode3/frame114，11.4秒**，位于左臂运动起点后约0.3秒。

已核对所选头部及双腕图像。目标是左手刚开始向接收方向移动，**不是**早先讨论过的episode30/frame155近距离交接姿态。参考 `configs/deploy/handover_normal_early_resume.json`，图像 `report/assets/handover/normal_early_resume_review.jpg` 和 `normal_early_resume_head.png`。离线构建/加载辅助代码 `kuavo_deploy/utils/handover_resume.py`，无ROS/机器人初始化。

### 执行顺序

1. 本次Recovery有效闭合→有效开启→第二次有效闭合。
2. 右手持续夹持，且胸前视觉或结束段范围任一通过。
3. 锁定完成证据、停止Recovery并等待静止；该路径不再重置投票追加第二轮视觉复核。
4. `HANDOVER_TO_NORMAL_PREPOSITIONING`：双臂使用同一五次插值进度同时移动到Normal早期接续目标。
5. `HANDOVER_NORMAL_READY`：实测到位、静止后清空Normal动作缓存并接管。

整个接续不发送EEF指令，不主动松手或重置机器人。只由关节插值改变双臂姿态；右手反馈低于0.25或左手反馈偏离插值开始值超过0.15则停止。原限位、单步SafetySupervisor、速度/加速度、最大位移、跟踪及到位检查保留。VLM失联仍暂停等待后重新规划，等待期间也保持右手夹持检查。无空间碰撞规划，固定双臂目标不能保证任意瓶子朝向都适合交接，Normal能否从该状态继续仍需实测。

`paired_motion` 和 `motion_monitor` 只新增可选gripper_check；Package没有传该参数，仍按原张手条件运行。Handover的固定G和current两个配置均增加 `handover_normal_resume_reference` 并采用新视觉Prompt，端口/checkpoint无需改动。

本次没有运行模型、服务或机器人。结束旧Handover Demo重新选9生效，Qwen/checkpoint不用重载。

本轮118项离线回归通过，两任务preflight、Normal接续参考关节限位、语法和diff空白检查通过。测试覆盖双臂共同插值进度、持瓶时不改变EEF、夹持丢失拒绝、VLM等待期间保留闭合右手、current入口仍不做预定位但退出允许接续插值，以及视觉/位置两条完成路径。


## 2026-11-17：默认 Recovery 入口替换为 backup19 的较早集中候选

用户确认采用 `report/assets/handover_backup19_entry/earlier_center_candidate.json`。默认 `lingbot_handover_demo.yaml` 的 fallen 参考改为 `configs/deploy/approach_entry/handover_fallen_backup19_early_v5.json`，继续使用现有 approach_center 双臂同步插值。

- 数据：`/media/data/training_data/task4-a_bottle_handover_failure/backup/lerobot`，全部19条。
- 真实姿态：episode0/frame51/5.1秒，首次闭合frame84前3.3秒，左右夹爪指令与反馈均0。
- 选择：在首次抓取前55–75%的关节运动弧长窗口，以episode等权统计关节与FK中位，再从205个真实帧联合选择接近分布中心者。该百分比不是在线ProgressMonitor进度。
- 右末端base_link原点约 `[0.49775, -0.28883, 0.16097] m`。19条窗口代表位置到新候选的距离中位数6.56 cm、90分位9.81 cm；不是保证所有摆放都对齐的预抓取目标。
- 原候选G文件保留，回退可将默认Demo的 `approach_center_references.fallen` 指回 `handover_fallen_colleague_G.json`。
- `current`对照配置仍不做入口插值。沿用持握保护：若入口时有夹爪闭合，仍走current以保留持物，不强制张手。
- checkpoint、norm、任务文本、退出门控与Normal接续目标沿用原配置；这里仅替换入口姿态，不代表已加载19条新数据训练出的权重。

没有启动或重启模型、ROS和机器人；退出旧Demo再按菜单9启动会读取新参考，无需重载常驻checkpoint或Qwen服务。


## 2026-11-18：Recovery 更新为 backup19 / global_step38100

服务配置：`configs/server/lingbot_handover_skills.yaml` 的 `handover_fallen`。Normal profile沿用原设置。

- 原始38100 HF仍含3247个键，其中1692个LoRA内部键与840个base_layer键；不能直接交给期待合并权重的部署加载器。
- 用仓库现有 `merge_lora_state_dict` 和 `save_model_weights` 在CPU上合并564层LoRA，保存至 `outputs/checkpoint_exports/handover_fallen_38100_merged/hf_ckpt`。未覆盖源checkpoint。
- 导出后1555个权重键的名称与形状均和已知可部署结构一致，没有LoRA或base_layer残留。导出溯源见该目录 `merge_provenance.json`。这里只进行了CPU张量处理，没有启动推理服务或模型推理。
- `checkpoint` 与 `training_config_path` 都指向独立部署目录；norm使用4076帧backup19的 `task4_right_hand_drag_and_pick_init.json`。chunk50，部署horizon25。
- 两个Handover Demo配置的Recovery任务文本同步为新数据集实际文本：`Drag the lying down bottle to the correct position and pick it up with right hand..`，不修改数据集文本。
- 入口仍为已选定的backup19 episode0/frame51；退出门控与Normal接续目标沿用之前设置。Package配置保持不变。

验证：10项现有离线配置/入口测试通过；默认入口与current两套配置的preflight通过；索引和全部1555项权重结构核对通过。没有运行真机或重启现有服务；尚未验证新checkpoint的实际动作效果。

这次更换了实际模型权重，需要退出旧skill_service，再用原命令启动：

```bash
python -m vlm_test.skill_service --demo-config configs/deploy/lingbot_handover_demo.yaml --gpu 1
```

Qwen服务可保留。checkpoint服务加载完成后，重新启动Demo，使客户端使用新的checkpoint、norm和任务文本。


## 2026-11-18：根据实测回退48120；动态入口仍为方案

用户反馈38100效果不佳，恢复 `handover_fallen` 的48120 checkpoint及其同目录训练YAML、6423帧旧norm、原训练任务文本。Normal不变。38100原始与合并导出均保留，没有删除或覆盖。当前默认入口仍为用户刚选定的backup19 episode0/frame51，本次只回退模型配套配置，没有自动恢复G或启用动态入口。

验证：旧权重1555个键且无LoRA内部残留；任务文本与旧数据集一致；10项离线配置/入口检查与两套Handover preflight通过。Package配置与当前固定入口文件摘要未变。没有操作服务或机器人；需要退出旧skill_service后重新启动，再启动Demo。

针对“按当前倒瓶位置选候选init”的建议（未实现、未启用）：

1. 从48120对应的30条Recovery示教中，在同类首次抓取前的approach阶段提取多个真实姿态，覆盖瓶子不同位置和长轴朝向；按分布聚类选约8个代表，不混合整个轨迹取均值。应审核候选头部/双腕图，关联瓶子在示教中的位置、方向与右手姿态。
2. 触发fallen后停止Normal、等待稳定，读取最新RGB。利用当前头部姿态适用的内外参、URDF FK，将候选末端及可解释的方向信息投影到当前图；不复用固定像素ROI。
3. 先按关节限位、当前实测姿态到候选位移和现有运动检查筛选，再结合瓶子位置、方向、候选预抓取关系及移动代价选择。VLM只在有限候选中选字母或X，不直接生成任意关节/IK目标。主监控输出仍为normal/fallen，入口选择是切换前的独立请求。
4. 复用现有受检双臂插值和夹爪保持约束，到位后才开始48120推理。没有适合候选、相机标定不适用或结果过期时不随意默认候选；先停止/重取新帧。投影点不是碰撞规划，不能据此宣称路径避障。

仓库 `precontact_entry.py` 已有候选投影、受限选择与位移筛选，但目前banks校验只接受front/multi/right；make_bank/overlay/feasible_candidates/prompt中的操作臂判断也将非right视为左臂。因此fallen还需要显式右臂适配、瓶子Prompt和独立候选库，不能直接启用Package配置。RGB候选选择可以先做，若后续接入标定并与RGB对齐的有效深度，可进一步使用三维瓶子位置；当前并未启用深度。


## 2026-11-18：启用按当前倒瓶画面选择动态入口

默认 `configs/deploy/lingbot_handover_demo.yaml` 已设置 `recovery_entry_mode: visual_precontact`，只配置fallen右臂候选库。仍用48120及其匹配的norm/任务文本；未改变退出门控、Normal接续目标或Package配置。详见 `report/25_HANDOVER_DYNAMIC_ENTRY.md`。

Normal检测到fallen → 停止并等待稳定 → 最新头相机RGB、候选FK投影与历史姿态小图 → 程序筛除超限/位移过大候选 → Qwen返回A–H之一或X → 双臂同步受检插值 → `VISUAL_ENTRY_READY` → 开始48120推理。

主监控仍是单帧RGB、normal/fallen二分类；入口辅助选择是每次切换前的独立请求，只有该请求含历史示教小图，不将历史图当作当前状态。入口后不增加任务状态二次复核，也不因normal取消已锁定的Recovery。

候选来自48120对应的30条Recovery数据，初始手指不满足张开条件的9/10号排除，其余28条在首次闭合指令前45–65% approach中提取episode等权的真实代表，经右臂FK与关节姿态聚类选8个真实帧。8个候选的头部、双腕图已离线查看；不是生成的均值关节目标，不宣称已标注无接触或碰撞可行。

默认15秒内完成辅助选择，最终结果的当前图像时间戳年龄不能超过3秒；主监控1.5秒有效期不变。X、无效字母、过期或没有可用候选均不默认固定姿态。`preserve_eef_on_switch` 保留夹爪指令；2026-11-18后续修正为仅右爪闭合时跳过动态入口、按current开始Recovery。左爪闭合不再跳过，候选筛选和同步插值也允许左爪保持闭合，不强制张手。显式current对照始终不做入口插值。

投影复用已有s49/head25模型标定；没有新增标定或运行时头部姿态测量。改变头部姿态需更新相机外参。FK投影点是末端坐标系原点，不是指尖TCP；原SafetySupervisor、限位和逐步运动检查保留，但没有桌面/瓶子碰撞路径规划。

日志在Demo session根目录：`entry_fallen_<stamp>_<attempt>_current.png`是当前原图，同名前缀`.png`是模型看到的当前投影＋历史小图拼图。`decisions.jsonl`记录投影合同、候选筛选、原始/解析输出、时间戳、耗时、候选ID、实际关节目标与VISUAL_ENTRY_PREPOSITIONING/READY状态。

验证：124项离线回归、Handover动态/current和Package三套preflight通过。测试包括fallen右臂投影/位移计算、命令早于反馈闭合的边界、历史图片及数据篡改拒绝、重叠投影不同姿态保留、无效/X/过期选择无回退、动态入口到位后才推理、闭爪保护与原Package流程。没有调用真实Qwen/VLA推理或机器人。

检查时现有 `outputs/handover_skill_servers/current.json`仍指向38100。先在终端B退出旧服务，再按原命令加载48120；Qwen不用重载。新服务ready后重新启动Demo（eval.py菜单9）才使用新策略。


## 2026-11-18：抓取失败分析与Recovery horizon16

最近三次 `20261118T102848_760186Z`、`20261118T103112_046786Z`、`20261118T103235_058067Z` 均实际使用48120，动态入口分别选B/A/B，已记录VISUAL_ENTRY_READY和RECOVERING，没有成功退出到Normal。主要可见问题是夹爪闭合后瓶子仍留在桌上，随后空手移动；夹爪闭合反馈不是接触/持瓶证明。详见 `report/26_HANDOVER_GRASP_FAILURE_20261118.md`。

用户要求把25改16：只在 `configs/server/lingbot_handover_skills.yaml` 的 `handover_fallen.args` 增加 `execution_horizon:16`，Normal仍用common25，训练chunk50、权重、norm、入口选择和退出规则未改。以10Hz名义频率，单次开放环动作从2.5秒缩短为1.6秒，实际周期还包含RPC耗时。这能更频繁重规划，但没有证明可单独解决抓取几何或跟踪误差。

两套Handover preflight验证Normal25/fallen16，现有5项Handover配置/协议测试通过。常驻服务仍加载25步，需终端B退出并重新启动skill_service后生效；Qwen可保留。没有运行机器人或重启服务。

## 2026-11-25：Recovery入口先释放闭合的右手

按用户最后指令，不再区分空握与持瓶：每次Handover进入fallen Recovery前，只要右手开合反馈超过0.15，就通过SDK右手专用接口发送 `[0,100,0,0,0,0]`，左手指令不变，不发送手臂运动命令。该行为也会释放实际持握的瓶子，替代此前“持瓶/闭合就保留右手”的入口规则。没有新增持瓶视觉Prompt。

配置为两套Handover Demo的 `handover_entry_release`：enabled=true，timeout=5秒，stable_seconds=0.5秒，open_threshold=0.15，arm_drift_tolerance=0.1 rad。沿用现有1-DOF右拇指主通道反馈；不宣称核验全部手指或接触状态。确认使用实际gripper时间戳，重复、过期反馈不能充当连续新样本。右手已经张开时不重发释放。

默认动态入口顺序：停止Normal并静止 → OPENING_RIGHT_HAND_BEFORE_RECOVERY → RIGHT_HAND_OPEN_BEFORE_RECOVERY → 候选选择 → 双臂同步插值 → VISUAL_ENTRY_READY → Recovery推理。反馈未能持续≤0.15达0.5秒、5秒超时、停止/暂停、漂移或释放后重新闭合时，都拒绝继续入口与Recovery动作，不回退到闭爪current。显式current对照也先释放闭合右手，但仍跳过手臂预定位。

释放发生在本次Recovery抓取计数器建立前，不计入内部抓取/释放次数；两次有效抓取及终点视觉/位置证据的退出规则保持。Package的原双手释放流程、配置和服务器未改。

134项离线回归及Handover动态/current、Package三套preflight通过；新增覆盖右手释放、左手闭合保持、反馈延迟/不响应、重复时间戳、漂移、取消和入口前确认顺序。未运行机器人或重启任何服务。只需重新启动Demo（eval.py菜单9），Qwen和checkpoint服务不需要重载。

## 2026-11-25：切换到约50 epoch的较早Recovery权重

用户怀疑过拟合，要求50 epoch左右做对照。原run按30 epoch保存；目前磁盘保留global_step_24060、36090、48120、60150，对应训练loss.jsonl中的60、90、120、150 epoch。50 epoch为step20050，只有训练日志，没有已保存checkpoint，因此选择最近的60 epoch。不能把较早checkpoint的加载成功视为已证实或解决过拟合。

CPU读取global_step_24060的DCP模型（不读优化器），复用仓库 `ckpt_to_state_dict(dcp)`、`merge_lora_state_dict` 和 `save_model_weights`，逐层FP32合并564层LoRA后存BF16 HF。输出：`outputs/checkpoint_exports/handover_fallen_epoch60_step24060/hf_ckpt`。1555个名称/形状与原可部署模型一致，全部权重为有限BF16值。DCP分片未修改，旧120 epoch HF未覆盖，训练CLI原样复制；epoch以源训练日志和merge_provenance.json为证。

`configs/server/lingbot_handover_skills.yaml`只替换fallen的checkpoint和training_config_path，仍使用原norm、任务文本、horizon16和denoising10。通过已有service manager的单Skill reload完成实际加载并通过metadata ready；Normal进程PID1838379保持，Qwen未重启。记录：`outputs/checkpoint_exports/handover_fallen_epoch60_step24060/deployment_verification.json`，模型加载日志仍在当前 `outputs/handover_skill_servers/20261125T093844_942067Z/fallen_server.log`，旧Recovery日志已由管理器归档。

9项配置/协议/单Skill重载离线测试及Handover preflight通过。只请求模型metadata，没有发起模型前向推理或机器人动作。重新通过原部署YAML运行eval.py菜单9即可使用新模型；入口、退出、容差和Prompt保持，便于同场景对照。

## 2026-11-25：借鉴接触前分布入口与首段接管

默认动态入口已替换为30条示教的人工接触前窗口，共577帧、episode等权完整14关节分布；seed42生成5个候选。Qwen只看当前RGB投影和候选高度，返回可用A–E或X，不再使用旧8张示教拼图或“小运动优先”。标注从同学项目复制并保留来源及SHA，对同一数据重新计算，不依赖她的运行服务。

同日后续修订：改为seed42先生成256个合格样本、按右末端位置聚类，再从各簇选择5个分散的实际样本；任意两点≥4cm且投影红点≥18像素。当前离线最小距离5.50cm/23.62像素，旧B/C/E最小仅1.23cm/4.47像素。约束不足时停止，不凑数；完整姿态、示教分布、限位和高度约束保留。该修改只改善入口覆盖，没有改变策略闭合时机。

入口到位后，新增首段关节小步接管，上限逐步增至0.025rad/指令，夹爪在衔接完成前保持，首个策略动作起12秒未衔接则停止。原预测和实际发送分别记录，抓取计数使用实际发送与反馈。当前60 epoch权重、norm、Recovery horizon16、主VLM与两次抓取/完成门控保持。详见[报告25](25_HANDOVER_DYNAMIC_ENTRY.md)。本次未运行机器人或重启任何服务，重新启动Demo即可生效；离线验证不代表真机抓取成功率。
