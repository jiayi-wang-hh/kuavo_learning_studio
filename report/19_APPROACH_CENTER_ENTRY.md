# Normal → Recovery：approach 中段分布的固定入口

2026-11-13。按用户要求启用 `recovery_entry_mode: approach_center`，替换在线 A–H 选择入口。VLM 继续判断 normal/front/multi/right 及原有投票，不负责选择姿态。现有权重、动作生成逻辑不变，不补采、不重新训练。

## 数据和方法

分析全部110条 Recovery demonstration：front50、multi30、right30。源数据分别是 `/media/data/training_data/task3_package_pick_and_place_failure_lerobot/` 下的 package_below_target_zone/lerobot、two_packages/lerobot、package_on_right_side/lerobot。文件SHA256及每条episode的窗口帧号写入 `configs/deploy/approach_entry/{front,multi,right}.json`，没有修改原始数据。

对 front/multi 用左臂、right 用右臂对齐 approach：以最初3帧关节角中位数为基准，平滑后的操作臂至少一个关节偏离0.06rad且持续3帧作为运动起点；对应夹爪反馈连续2帧超过0.15作为开始闭合的代理终点，取其前一帧。对操作臂平滑关节轨迹计算累计路程，以路程的30%～50%作为 approach 中段，保留双手张开（反馈绝对值≤0.15）的真实帧。不按固定秒数截取；停顿不会人为拉长某段的进度。异常或缺失episode有明确排除原因，不补造帧；本次110条全部有效。

**开始闭合不等于首次接触。** 这是传感器代理边界，不宣称自动精确识别了接触时刻。已逐条读取110条episode各一个窗口中间帧的头部/对应腕部配对图，并单独检查最终三个代表帧，支持把选中姿态作为张手接近准备位；不是对所有窗口帧的逐帧接触标注。生成器支持 `--bounds` 提供按episode的视觉修订起止帧，格式 `{"0":{"start_frame":10,"end_frame":30}}`，未覆盖episode仍用运动/夹爪代理。

每条episode权重相等，窗口内各帧平分该episode权重；计算完整14维双臂关节角均值、协方差、标准差。使用距离整体均值最近的一条真实实测姿态作为执行目标，保留两臂组合，不直接执行数值均值。

| Skill | Episodes | 中段样本数 | 代表 episode / frame | 所在 approach 进度 | 与14维均值的L2距离(rad) |
|---|---:|---:|---|---:|---:|
| front | 50 | 503 | 25 / 35 | 45.3% | 0.121 |
| multi | 30 | 132 | 26 / 25 | 38.7% | 0.076 |
| right | 30 | 200 | 0 / 41 | 41.7% | 0.115 |

## 分布检查与边界

对episode均值的操作臂7维姿态做一/二成分对角协方差GMM检查（固定随机种子，仅离线）。front的二成分BIC改善21.94，分组29/21、标准化中心间距2.81，存在分组倾向；right改善21.17，分组28/2，存在少数偏离轨迹；multi的二成分BIC反而更差。**没有将三种任务都宣称为严格单峰集中分布，也没有丢弃少数episode后伪装成全集中心。**

作为用户指定的单固定入口基线，保留全体episode的中心，选用与其接近且经过图像检查的真实姿态；front/right的分散性和拟合结果写进review。它不保证对所有包裹位置都同样适用，是否需要子场景入口应根据真机结果再决定。中段样本到整体均值的L2距离95%分位数分别为front0.869rad、multi0.317rad、right0.716rad。

代表姿态还用s49 URDF FK离线核对。左右末端原点在base_link下坐标（米）分别：front [[0.341,0.015,0.287],[0.422,-0.261,0.200]]；multi [[0.478,0.101,0.292],[0.372,-0.215,0.203]]；right [[0.349,0.219,0.223],[0.452,-0.328,0.188]]。坐标是模型末端原点，不是标定指尖或桌面净空。

## 在线执行

正常异常投票确认 → 停止Normal、清动作缓存 → 既有夹爪准备/静止检查 → **双臂同步插值到对应的固定中心代表姿态** → 实测到位和静止 → 启动已锁定的Recovery。

没有入口VLM字母请求，不需要相机参数计算目标，不启动Progress Monitor，不恢复A1/A2授权门槛，不增加插值前后的异常类型二次复核。插值继续复用速度/加速度/限位/位移上限、反馈与相机新鲜度、SafetySupervisor和到位确认。FK仅用于离线审计，仍无黄色平台或供料区几何避障。

三个固定文件在启动时读取并检查关节限位，未审核或目标被修改会拒绝。启动日志记录 `approach_center_reference`（含目标、数据来源与代表帧）；每次执行状态为 `APPROACH_CENTER_PREPOSITIONING` / `APPROACH_CENTER_READY`，轨迹使用已有paired_motion日志。共享运动函数的最终反馈事件仍叫 `bag_initial_final_feedback`，实际目标来源以reference/source和上述状态为准。

**multi退出不变**：成功三秒窗口及停后复核通过后，插值至部署配置 `inference.go_bag_path` 最后一条 `/kuavo_arm_traj`，再恢复Normal。

## 使用与复现

常驻Qwen与checkpoint服务无需因入口算法改变而重新加载（原visual_precontact已关闭Progress Monitor）。退出旧Demo后，从eval.py重新选择9即可使用当前配置。旧入口可通过配置或 `--recovery-entry-mode bag_initial|visual_precontact|anchor` 对照；新的模式是 `approach_center`。

离线重建示例，不启动模型或机器人：

```bash
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m kuavo_deploy.utils.approach_entry \
  --dataset /media/data/training_data/task3_package_pick_and_place_failure_lerobot/two_packages/lerobot \
  --skill multi --output /tmp/multi_approach_pending.json
```

重建文件默认 `review_status: pending`，需检查图像和分布后才能作为部署入口。当前三个部署文件已记录此次离线审核、图片来源/hash及目标hash。不要直接把待审核文件覆盖进当前部署目录。

审核图：

- [三个中心代表的头部/腕部对照](assets/approach_entry/centers_review.jpg)
- `report/assets/approach_entry/{front,multi,right}_episodes_*.jpg`：110条episode各一个窗口中间帧。

60项离线测试通过：包括时间伸缩不改变路程进度窗口、左右臂选择、无approach/无闭合时拒绝、episode等权统计与实测目标选择、审核/目标hash校验，以及三个Skill的真实控制器假环境流程、同步插值与multi返回目标回归。未运行模型或机器人，尚无成功率提升证据。

2026-11-13：按用户最新要求，multi_exit_delay_seconds 从5.0改为3.0，停后复核与返回目标不变。

2026-11-13 后续退出目标更新：multi不再返回start bag最后帧，改为Normal示教中左手空闲、右手刚前移的完整双臂实测姿态。入口approach_center保持不变；最新退出方案见 `report/20_MULTI_NORMAL_EARLY_APPROACH_HANDOFF.md`。
