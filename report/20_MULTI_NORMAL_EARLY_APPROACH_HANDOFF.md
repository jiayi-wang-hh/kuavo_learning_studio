# Multi 退出后的早期 Normal 接续姿态

2026-11-13。用户希望左手空闲、右手刚开始前移，仍离平台包裹较远，用本体姿态给Normal提供阶段线索。因此替换之前的start bag最后帧目标；不是把手直接插到抓取位置，也不新增学习型过渡。

## 数据选择

从 `/media/data/training_data/task3_package_pick_place_pack_flip_lerobot/lerobot` 的200条Normal episode扫描首个左右手周期。先找左手有效闭合→松开，再找右手首次闭合之前的片段，要求：双手张开、左臂在0.5秒邻域内每关节变化不超过0.04rad、右臂自左手松开后到右手抓取前累计关节路程进度处于8%～30%。每条episode取最接近18%的候选。

11条episode通过这个更早的窗口筛选。候选列表及源parquet SHA256保存在 `report/assets/normal_handoff/candidates.json`，不强行要求所有200条都有相同交接时刻。筛选中的关节路程进度不等于末端到包裹的距离；有些候选主要侧移或下降，因此还结合FK和图像检查。

最终选定 **episode30 / frame155 / 15.5秒** 的完整14维实测姿态。对照该episode左夹爪松开时，FK估计右末端变化为 `[+0.051,+0.056,+0.018]` 米，表示示教中已经略向前、向内且抬高。**这是示教两个状态的差值，不是承诺真机从当前multi结束姿态只移动5cm。** 真实返回路程取决于当前反馈。

头部及双腕画面显示：左手空、已离开平台，右手张开并与包裹仍有明显间隔。审核图 `report/assets/normal_handoff/early_candidates_review.jpg` 的中间一行是最终选择。该姿态不是110条旧中段候选的中心，也不再使用Recovery approach入口分布作退出目标。

目标文件 `configs/deploy/package_multi_normal_handoff.json` 记录原始episode/frame、源数据hash、目标角度hash和图像审核说明。不拼接左右手、不执行逐关节平均。

## 运行流程

Multi成功三秒窗口 → 停后场景/夹爪复核 → **双臂同步插值到Normal早期右手approach姿态** → 实测到位/静止 → 清空Normal缓存，读取最新画面和本体状态，恢复Normal。

配置：

```yaml
multi_return_to_entry: false
multi_return_to_bag_last: false
multi_normal_handoff_reference: configs/deploy/package_multi_normal_handoff.json
```

三个退出目标互斥；front/right流程不变，三种Recovery的固定approach_center入口也不变。启动记录 `multi_exit_normal_handoff_reference`；插值状态 `MULTI_RETURN_TO_NORMAL_APPROACH` / `MULTI_NORMAL_APPROACH_READY`。

复用当前速度、加速度、限位、最大位移、双手张开、反馈/图像新鲜度、SafetySupervisor与到位检查，运动失败则不恢复Normal。仍无桌面避障。不额外引入Progress Monitor、动作缓存回放或新的VLM接续阶段判断。

本体姿态只是观测线索，不是显式设置Normal内部progress，也不保证一定不再从左侧取料；需要实测检查第一段Normal动作是否继续处理平台包裹。该改变尚未验证衔接效果。

## 验证与复现

64项离线测试及无模型、无ROS、无动作preflight通过；未运行机器人。包含新候选条件、缺失松手/左臂仍运动时拒绝、审核目标hash、真实控制器假环境中新的返回目标与先到位再恢复Normal的顺序回归。

扫描工具不启动机器人：

```bash
/home/kuavo/miniforge3/envs/lingbotvla/bin/python -m kuavo_deploy.utils.normal_handoff \
  --dataset /media/data/training_data/task3_package_pick_place_pack_flip_lerobot/lerobot \
  --output /tmp/normal_early_handoff_candidates.json
```

退出旧Demo，重新从eval.py选择9生效；常驻Qwen和checkpoint无需重载。
