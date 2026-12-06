# 三种 Recovery 的数据集候选入口

2026-11-13。入口改为 `visual_precontact`，保留 anchor、bag_initial 两种旧模式。multi 成功五秒后、停后复核通过，仍同步插值回到本次实际进入姿态，再恢复 Normal。退出条件与分类投票机制不变。

## 候选来源与生成

实现：`kuavo_deploy/utils/precontact_entry.py`。数据集分别是 `task3_package_pick_and_place_failure_lerobot` 下的 package_below_target_zone/lerobot、two_packages/lerobot、package_on_right_side/lerobot。

front 为50条 episode、multi/right 各30条。每种任务生成8个候选，总24个。对 front/multi 观察左夹爪、right 观察右夹爪，寻找连续3个采样帧反馈≥0.5的首次闭合起点。以该时间为基准，选择前4秒到前1秒（右开区间）的数据，保留双夹爪反馈绝对值≤0.15的样本。缺少有效窗口的 episode 不补帧、不使用其他任务样本。

每条 episode 在窗口中选择距逐关节中位数最近的一条实测姿态。再对这些代表姿态逐关节标准化（标准差下限0.05 rad），先选距整体均值最近的代表，再用最远点法逐个增加到8个。每个候选是完整14维实测关节角；不使用均值姿态或高斯采样作为执行目标。生成文件保存源 parquet SHA256、episode/frame/timestamp、每条轨迹所取窗口，便于复现。

与同学当前方案的区别：她使用视觉审核的首次接触窗口及分布候选；这里自行从本项目数据生成实测候选，用夹爪闭合信号保守前移窗口。夹爪闭合不等于首次接触，因此这些只是启发式接触前候选，不声称已经逐帧审核整个窗口。

离线重生成，例如：

```bash
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m kuavo_deploy.utils.precontact_entry \
  --dataset /media/data/training_data/task3_package_pick_and_place_failure_lerobot/two_packages/lerobot \
  --skill multi --output configs/deploy/precontact_entry/multi.json
```

## 在线选择与执行

正常的 front/multi/right 触发投票后，停止 Normal，按照既有规则张开夹爪、等待静止。读取已订阅头相机最新RGB及原始时间戳，要求≤现有 max_observation_age；不另开相机，不发送第二张参考图。

对各候选用 s49 URDF 计算操作手末端坐标，使用头相机内参和 base_from_color 投影到这一帧：front/multi 为左末端，right 为右末端。候选仍保留完整双臂姿态。画面外、关节越界及标记相距不足22像素的候选不显示，因而实际可见候选可能少于8个。没有可见候选则停止，没有默认候选。

给现有常驻 Qwen 单张标注图和场景专属选择描述，只接受可见的一个 A–H 字母。该入口选择请求与 normal/front/multi/right 的持续监控请求独立，不进入监控投票；监控分类的 Prompt 不变。服务忙409时重新取最新帧重试，默认总等待10秒；选图推理结束时图像年龄超过3秒则丢弃重取。无效字母、超时、投影失败直接停止，不回退 bag/均值。

选中后取出原候选14维角度，复用已有同步双臂插值、限位/速度/加速度、夹爪张开检查、反馈新鲜度与到位确认；完成后运行已锁定 Recovery。没有追加异常类型二次复核，也未重新引入 Progress Monitor 或A2门槛。

服务使用现有 generic generation 接口请求 max_new_tokens=1；旧常驻服务可能仍固定使用24作为生成上限，但严格解析器只接受单个可见字母，额外文字不执行。normal/front/multi/right 的约束单token分类接口不变。

## 标定与限制

用户确认同一台机器人、同一相机安装与头部姿态，因此保存了同学的 s49/head25 内参及模型变换副本，来源明确记在 camera.json。该变换本身是经人工接受的URDF模型估计，**不是新测量的精密外参**。只接受848×480，不默默调整裁剪/缩放。更换相机安装、头部姿态或机器人模型后必须更新投影参数。

投影点只表达末端原点的位置，不表达完整手部姿态或前臂扫掠范围。候选选择和现有 SafetySupervisor 都不构成供料区/黄色平台全路径避碰规划。

## 配置、日志与离线检查

`configs/deploy/lingbot_skill_demo.yaml` 当前启用 `recovery_entry_mode: visual_precontact`，保留 `recovery_initial_bags` 以便切回 bag_initial。CLI `--recovery-entry-mode` 同样接受三种模式，checkpoint service 的该模式禁用 Normal Progress Monitor，与原 baseline 一致。

Demo 会话目录保存 `entry_<skill>_<stamp>_<attempt>.png`；decisions.jsonl 中 `entry_visual_response` 保存 Prompt、原始回复、图像时间戳、投影位置，`entry_visual_selected` 保存选中的 episode/frame 和执行目标。入口运动继续沿用 BAG_INITIAL_PREPOSITIONING/READY 旧事件名，reference.source 会明确标出 dataset measured precontact candidate；这些旧事件名不代表实际使用了 bag 第一帧。

离线预览在 `report/assets/precontact_entry/`：各任务候选A所在示教帧及投影标注、来源JSON。三张均已读取检查；只确认图像可读和投影可见，不等于实机选择/避碰验证。未启动模型、ROS节点或机器人。

## 2026-11-13 改进：审核帧与运动预筛选

上述初版“闭合前4～1秒”的自动候选生成仍保留为离线提议工具，但当前部署不再接受未审核的该版本候选。原始候选文件保存在 `configs/deploy/precontact_entry/*_heuristic_v1.json`。

逐项读取了24个候选的头相机＋操作手腕相机配对图，发现张手不能排除手指已经靠近包裹。对 front 全部候选及 multi/right 部分候选向前寻找更保守的准备帧，重新读取配对图检查。最终保留的是明确列出的实测帧，不再从闭合时间窗口自动替换这些帧。**审核只覆盖最终24个准备帧，不是110条轨迹逐帧首次接触标注**，也不表示测得了手指与包裹的真实距离。检查人是 Codex，对应图片及结论都可再次人工复核。

每个 `*_review.json` 保存8个批准帧、审核图路径及SHA256、数据源SHA256和姿态摘要。生成器 `--review-file` 从真实 parquet 重建对应帧，拒绝源数据hash不一致、缺帧、重复帧、非有限状态及夹爪未张开的帧。部署 `require_visual_review: true`，检查审核清单hash及每个候选的 episode/frame/关节角hash；修改候选后必须重新审核、生成。

离线复现命令在之前命令基础上增加：

```bash
--review-file configs/deploy/precontact_entry/multi_review.json
```

当前几何覆盖的审计数据在 `report/assets/precontact_entry/coverage_reviewed.json`。操作手末端XYZ方向跨度（cm）分别为 front [16.7,25.0,7.2]、multi [12.4,15.1,9.7]、right [16.8,21.1,14.5]；候选最小末端间距分别4.2、3.0、5.7cm。它们描述有限候选集合，不代表整个工作空间均可覆盖。没有用高斯采样补充未采集姿态。

在线选择前，读取最新16维关节/夹爪反馈，先检查双手张开，剔除任一关节位移超过现有 max_transition_delta 的候选；没有合格候选即停止，不请求VLM。计算每个候选的操作手/另一只手移动量和按现有速度、加速度约束预计的轨迹时间，详细记录 `entry_motion_prefilter`，把简短的预计时间及另一只手移动量给VLM作为选择依据。提示词要求选准备位，不是越接近包裹越好；相近条件优先更少移动另一只手。允许单token `X` 表示没有合适候选，收到后记录 `entry_visual_rejected` 并停止，不插值、不回退默认姿态。

复用的反馈、到位、SafetySupervisor检查及multi五秒后返回流程不变。上述预筛选依然没有桌面障碍几何，因此不宣称实现了避障。当前选择仍由VLM在程序筛选后的可见候选中做出，运动分数是辅助信息，不是经过实机优化的排序代价。

验证：8项候选准备/投影/解析/源数据一致性/运动预筛选离线测试及52项控制器、入口、配置、同步插值、监控恢复测试通过；配置可加载，未运行模型或机器人。候选审核图 `front_review.jpg`、`multi_review.jpg`、`right_review.jpg` 可查看，图像预览文件已同步更新到新姿态。

## 2026-11-13 Multi 退出目标改为 start bag 最后命令

按用户最新要求，`multi_return_to_entry: false`、`multi_return_to_bag_last: true`。multi 成功五秒窗口及停后复核通过后，读取部署配置 `inference.go_bag_path` 的最后一条 `/kuavo_arm_traj.position`（记录单位度，转弧度），双臂同步插值到该姿态，再恢复 Normal。与菜单6使用同一个目标来源，但复用Demo现有受限插值及到位确认，不复用菜单6的固定10秒线性发送逻辑。不是Recovery示教bag的最后一帧，也不倒放整条bag。

启动时只读加载目标并检查关节范围，记录 `multi_exit_bag_reference`；返回过程记录 `MULTI_RETURN_TO_BAG_LAST` 和 `MULTI_BAG_LAST_RETURNED`。失败则停止，不进入Normal。front/right及新的候选入口流程不变。仍无桌面避障。
