# Backup 19：靠近瓶子的固定 Recovery init 候选

2026-11-17，纯离线分析；没有改变 Demo、checkpoint、norm 或数据集，没有运行机器人。

最新推荐候选（用户要求再早一些、更集中）：`earlier_center_candidate.json`，episode 0 / frame 51 / 5.1秒，对应 `earlier_center_head.png`、`earlier_vs_previous.jpg`。在55–75% approach窗口中用同一关节+FK方法选出，19条205个候选帧全部纳入。右末端分布到候选的距离中位数6.56 cm、90分位9.81 cm，之前85–95%候选为7.73/13.34 cm；关节分布半径中位数0.439 rad，之前0.523 rad。比之前同episode的frame73早2.2秒，距离首次闭合frame84还有3.3秒，双手指令和反馈均0。后续正文描述的是之前较晚候选的分析记录，保留用于对照。所有候选都未接入部署。

来源：`/media/data/training_data/task4-a_bottle_handover_failure/backup/lerobot`，全部19条/4076帧。

用户要求：尽可能靠近瓶子，同时取较集中分布中的姿态。因此这里使用第一次抓取前 approach 晚期，不使用整个轨迹或最初空手等待段。

方法：复用 `late_window`，用右臂累计关节运动弧长划分 approach，闭合边界取右手 command/feedback 首次 >0.15 的更早者。比较30–50%、70–85%、80–90%、85–95%四个窗口；最新候选在85–95%窗口中。这个百分比是关节运动阶段，不是任务进度百分比或经过时间比例，也没有证明手到瓶子的物理距离最短。

每条示教先求该窗口的14关节中位，再由19个episode等权求关节中位。另用同一组episode代表姿态的URDF FK求右末端位置的坐标中位。选择真实帧时，同时最小化：

```
(||q - q_median|| / median_episode_joint_radius)^2
+ (||FK_right(q) - xyz_median|| / median_episode_position_radius)^2
```

归一化尺度来自19条数据，不是安全、可达或避障阈值。全部19条均保留，没有只挑一个小簇后声称覆盖全体。

最终真实代表：**episode 0 / frame 73 / 7.3秒**（零起编号）。这恰好来自episode0，但由全部19条的关节与FK联合统计选出，不是按文件顺序直接拿第一个bag的首帧。首次闭合发生在frame84，候选早1.1秒；左右夹爪的实测值与指令值均为0。已查看头部与双腕图。张手不证明没有接触瓶子。

右末端原点 `base_link` 坐标约 `[0.5346, -0.2325, 0.1302] m`，不是离桌高度或瓶子TCP。它离19条晚期分布的右末端位置中位约1.20 cm。与关节中位的14维L2距离0.150 rad，最大单关节差0.114 rad。

分布限制：19条晚期代表右末端到此固定候选的距离，中位数7.73 cm、90分位13.34 cm、最大17.30 cm，**不是很紧的分布**。瓶子摆放、朝向有变化；不能保证同一个固定姿态对每个瓶子都刚好预对准。这里只是固定入口的统计代表，不是瓶子相对姿态控制、碰撞认证或已验证的策略续接点。

候选还没有接入部署，当前 Demo 入口仍按原配置执行。后续若采用，应与这19条数据微调出的checkpoint配套验证，不能仅根据该姿态承诺消除提前闭合。

复现：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
PYTHONPATH=. /home/kuavo/miniforge3/envs/lingbotvla/bin/python report/assets/handover_backup19_entry/late_candidate.py
```


更早候选复现：`PYTHONPATH=. /home/kuavo/miniforge3/envs/lingbotvla/bin/python report/assets/handover_backup19_entry/earlier_candidate.py`。已核对早晚两帧的头部与双腕画面。


部署更新：用户随后确认替换，第51帧候选现已导出到 `configs/deploy/approach_entry/handover_fallen_backup19_early_v5.json`，默认 `lingbot_handover_demo.yaml` 已指向该文件。先前“未部署”文字记录的是离线选样阶段；这里的更新表示下一次Demo启动读取新入口，不表示已运行机器人。原分析候选JSON仍保持不可直接部署的审计状态。
