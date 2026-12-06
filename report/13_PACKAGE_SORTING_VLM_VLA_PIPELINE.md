# 13. Kuavo Package Sorting：VLM + VLA 完整操作 Pipeline

> 当前Package统一规则已更新为三种failure三选二、否则normal，详见[23_UNIFIED_PACKAGE_FAILURE_POLICY.md](23_UNIFIED_PACKAGE_FAILURE_POLICY.md)。早期分节的连续票数和multi专用条件以23号报告为准。


> 2026-11-12 当前规则更新：anchor 和 bag_initial 均取消 Normal 的 A2／左夹爪周期授权门控。从启动开始，新鲜场景结果即可投票；仍需连续3次同类异常、停稳复核。Recovery成功退出所需的对应夹爪有效闭合→开启保持不变。下文涉及旧A2或松手授权的说明均已被本条取代。anchor入口仍要求历史锚点及当前双手张开，早期缺锚点会停止。

> 本文是当前完整操作流程；[14_TASK_ANCHOR_ROLLBACK.md](14_TASK_ANCHOR_ROLLBACK.md) 是其中 multi/right 历史锚点回退模块的详细说明，两份文档描述同一实现。

更新日期：2026-11-10。根据本次工作区代码和 YAML 整理，当前分支为 `lingbot_vlm_vla`（progress已快进合并，本地分支已删除）。后续参数修改以实际配置及每次运行保存的 settings/session 为准，不以聊天中的历史数值为准。

本文包含环境、相机、模型常驻、纯相机测试、单技能测试、自动 Demo、切换规则、日志检查、退出与换 checkpoint 流程。下面的启动命令供操作者执行；编写文档本身不会启动训练、模型、ROS 或机器人。

## 1. 系统分工与数据流

```mermaid
flowchart TD
    H[头部 RGB 与 header timestamp] --> M[Passive VLM Monitor：最新单帧]
    M --> Q[常驻 Qwen3.5-9B：HTTP 5560]
    Q --> M
    M --> J[本次会话 events.jsonl：判断与时效记录]
    J --> C[Demo 控制器：投票与状态机]
    O[头部/双腕 RGB + 双臂/手部反馈] --> C
    C --> N[Normal VLA：ZMQ 5557]
    C --> R[front VLA：5558 / multi VLA：5559 / right VLA：5561]
    N --> A[动作]
    R --> A
    A --> S[原 env.step 与 SafetySupervisor]
    S --> K[Kuavo SDK / 机器人]
    K --> O
    N --> P[Progress Monitor：观测绑定的阶段预测]
    P --> B[本次历史 buffer：实际反馈与已执行动作]
    C --> E[front：原右臂参考入口]
    C --> T[multi/right：历史单臂回退与恢复后接续]
    B --> T
    P --> G[A2门控：左闭合后开启 + 放置阶段证据]
    G --> C
    E --> ES[原 env.safe_control_arm 与 SafetySupervisor]
    T --> ES
    ES --> K
```

- Qwen 只返回场景类别，不直接发动作。
- 四个 VLA server 常驻，各自保留模型权重与动作缓存；只有当前被选中的技能生成/提供动作，不代表两套 VLA 同时控制机器人。
- Demo 控制器读取 Monitor 判断，调用对应 server，并通过现有机器人环境提交动作。
- 技能切换会重置服务端缓存，不重新加载权重，也不在切换时调用 `env.reset()`。当前 `task_anchor.enabled: true`：三类持续判断，但仅在本轮A2后授权切换；front/multi/right分别选择左右臂稳定锚点并直接插值，Recovery后也直接返回接续状态；front旧bag入口已关闭。
- VLM 与 VLA 分进程并行；当前 VLA 客户端是同步动作提交方式，`async_inference: false`。这不影响 VLM 在另一进程并行运行。
- 单独运行 Passive Monitor 时只有观察与记录；由 `eval.py` 菜单9启动 Demo 时，外层控制器才会自动切换技能。

## 2. 文件与配置分工

| 文件 | 用途 |
|---|---|
| `configs/deploy/deploy_lingbot_package.yaml` | Normal/Recovery 共用的机器人、相机、控制配置 |
| `configs/deploy/total/deploy_total.yaml` | 部署默认值、话题、关节映射、异步选项等 |
| `configs/deploy/lingbot_skill_demo.yaml` | 自动 Demo 的模型服务连接、Prompt、投票、超时、Recovery 入口参数 |
| `configs/server/lingbot_package_skills.yaml` | 自动 Demo 的 Normal/front/multi/right checkpoint、训练配置、norm stats及各自端口 |
| `configs/server/launcher.yaml` | 原有单模型 launcher 的配置，通常5555；不是双技能 Demo 的 checkpoint 配置 |
| `vlm_test/prompts/package_three_recoveries_platform_relative_v7.json` | 当前 VLM 场景分类 Prompt |
| `vlm_test/qwen_service.py` | 单独常驻加载 Qwen |
| `vlm_test/skill_service.py` | 单独常驻加载四个 VLA checkpoint |
| `vlm_test/passive_vlm_monitor.py` | ROS 相机订阅、单帧判断、时效检查、图片与判断记录 |
| `kuavo_deploy/eval.py` | 用户操作入口 |
| `kuavo_deploy/src/scripts/script_skill_demo.py` | 自动技能控制器 |
| `kuavo_deploy/utils/recovery_entry.py` | front 的 bag 实测参考与复用的限速插值 |
| `kuavo_deploy/utils/task_anchor.py` | 本次运行历史、单臂锚点选择、回退和接续检查 |
| `progress_monitor/online_monitor.py` | Normal 新 action chunk 的 prefix 特征阶段分类 |

`deploy_lingbot_package.yaml` 中 `pretrained_path` 在 client 模式不选择服务端 checkpoint。单独运行与双技能 Demo 使用的 server 配置不同，修改前先确定启动模式。

### 当前模型快照

| 服务 | 模型 | 端口 | 当前分配方式 |
|---|---|---|---|
| Qwen | `/media/data/jiayi/hf_model/Qwen3.5-9B`，NF4 权重、BF16计算 | HTTP `127.0.0.1:5560` | 独立终端 `CUDA_VISIBLE_DEVICES=0` 示例 |
| Normal | `task3_pacakge_lora/global_step_66480/hf_ckpt` | ZMQ `127.0.0.1:5557` | skill_service 读取实际 `vla_gpu`；当前配置为 `"0"`，可用 `--gpu` 覆盖 |
| front | `task3_package_lora_failure/package_below_target_zone/vlm_action_bs16_ga1_vs8/checkpoints/global_step_39620/hf_ckpt` | ZMQ `127.0.0.1:5558` | 与 Normal 同一张卡 |
| multi | `task3_package_lora_failure/two_packages/vlm_action_bs16_ga1_vs12/checkpoints/global_step_39750/hf_ckpt` | ZMQ `127.0.0.1:5559` | 与 Normal 同一张卡 |
| right | `task3_package_lora_failure/package_on_right_side/vlm_action_bs16_ga1_vs12/checkpoints/global_step_50000/hf_ckpt` | ZMQ `127.0.0.1:5561` | 与 Normal 同一张卡 |

Normal checkpoint 完整路径：

```text
/media/data/jiayi/outputs/kuavo_lingbotvla/task3_pacakge_lora/global_step_66480/hf_ckpt
```

Recovery checkpoint 完整路径：

```text
/media/data/jiayi/outputs/kuavo_lingbotvla/task3_package_lora_failure/package_below_target_zone/vlm_action_bs16_ga1_vs8/checkpoints/global_step_39620/hf_ckpt
```

各自的 `training_config_path` 均指向各自 `hf_ckpt/lingbotvla_cli.yaml`，norm 分别为：

```text
/home/kuavo/jiayi/kuavo_learning_studio/kuavo_model/external_models/lingbot-vla/assets/norm_stats/kuavo_package.json
/home/kuavo/jiayi/kuavo_learning_studio/kuavo_model/external_models/lingbot-vla/assets/norm_stats/task3_package_failure/task3_package_below_target_zone.json
```

新技能对应文件：

| 标签 | 数据路径 | norm（`assets/norm_stats/task3_package_failure/` 下） | 恢复动作 |
|---|---|---|---|
| multi | `/media/data/training_data/task3_package_pick_and_place_failure_lerobot/two_packages/lerobot` | `task3_two_packages.json` | 左手将平台上左侧包裹放回左侧供料区 |
| right | `/media/data/training_data/task3_package_pick_and_place_failure_lerobot/package_on_right_side/lerobot` | `task3_package_on_right_side.json` | 右手将右侧桌面包裹放回黄色平台 |

`two_package/lerobot`（单数）不存在，实际训练路径是`two_packages/lerobot`。新两组各30条演示，multi为4250帧、right为3364帧，均10Hz。上述定义由任务文本、手部统计和代表性画面确认，尚未做新四分类准确率评测。

当前四技能 server：`which_arm: both`、`execution_horizon: 25`、`num_denoising_step: 10`、`use_compile: false`、`use_fp32: false`。训练 chunk 为50帧，服务取前25步使用；10 Hz 是动作控制频率，并非每秒完整模型推理10次。

## 3. 一次完整运行的终端分配

### 从旧二分类服务升级（本次修改后首次必读）

先停止当前Demo，再关闭旧Qwen与旧skill_service；**两种常驻服务都需要重新启动一次**。Qwen增加了单token白名单协议，旧服务metadata不含one_token_supported时会明确拒绝，不会偷偷再加载；旧双技能manifest与新四技能配置不匹配也会拒绝。升级完成后，多次运行Demo继续复用这些权重。

四个VLA同时驻留同一配置GPU，显存占用会增加；只做了文件和逻辑检查，尚未测量四模型同时加载的显存峰值。Prompt新四分类没有自动继承旧二分类准确率。v2/v3/v4 Prompt与旧结果保持原样，显式指定旧JSON Prompt可复现旧Monitor协议；四技能Demo要求单token Prompt，当前为v6；v5保留作对照。



| 终端 | 工作 | 是否允许产生机器人动作 |
|---|---|---|
| A | Qwen 常驻服务 | 否 |
| B | 四个 VLA checkpoint 常驻服务 | 否，只生成/提供动作 |
| C | `eval.py` / 自动 Demo | 是 |
| D（可选） | `tail` 日志或只读相机检查 | 否 |

不要在自动 Demo 运行时再启动其他机器人动作客户端。纯相机测试也不要与 Demo 同时持续请求同一个 Qwen 服务：该服务一次只接受一个推理请求，忙时拒绝，不为旧帧排队。

## 4. 环境与相机准备

项目目录：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
```

当前使用两个 conda 环境：

- `lingbotvla`：模型服务、机器人 SDK、`eval.py`。
- `qwen35`：Qwen、Transformers、bitsandbytes、Monitor。

项目根目录 `.venv` 已删除，不再执行 `source .venv/bin/activate`。终端如果还残留旧激活状态，先 `deactivate`，再激活需要的 conda 环境。`kuavo_learning_studio.egg-info` 是项目安装元数据，已保留。

需要 ROS 的终端沿用已确认的机器人 ROS 网络配置，并加载 ROS：

```bash
source /opt/ros/noetic/setup.bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
```

以下是只读检查：

```bash
echo "$ROS_MASTER_URI"
rostopic info /cam_h/color/image_raw/compressed
rostopic echo -n 1 /cam_h/color/image_raw/compressed/header
date +%s
rostopic hz /cam_h/color/image_raw/compressed
```

`rostopic hz` 持续显示，按 Ctrl+C 退出。不要把 ROS header 的设备运行秒数与 Unix 系统时间混用。头相机此前已由操作者将 Orbbec 的 `time_domain` 设置为 `system`；若重新部署后出现时钟域问题，应检查相机发布端，不在接收端重写时间戳。

| 来源 | 话题 |
|---|---|
| 头部 | `/cam_h/color/image_raw/compressed` |
| 左腕 | `/cam_l/color/image_raw/compressed` |
| 右腕 | `/cam_r/color/image_raw/compressed` |
| 双臂反馈 | `/sensors_data_raw` |
| 灵巧手反馈 | `/dexhand/state` |

VLM 只读取头部；VLA 使用三路图像和16维状态（左臂7＋左手1＋右臂7＋右手1）。自动 Demo 会校验这些来源的最新时间戳。

### 不加载模型的 Monitor probe

```bash
/home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.passive_vlm_monitor \
  --deploy-config configs/deploy/deploy_lingbot_package.yaml \
  --probe-only
```

只订阅检查约5秒，不加载 Qwen，不调用 VLA，不发送动作。`camera_source_confirmed` 记录实际 publisher、frame_id、时间戳。没有 ROS feed 时不会得到有效 probe。

若相机未启动，沿用机器人已有相机启动流程。历史确认相机运行在 `kuavo-up`，原脚本为：

```bash
# 在 kuavo-up 上、确认没有重复启动的相机进程后执行
bash /home/leju_kuavo/kuavo_data_pilot/src/kuavo_data_pilot_bin/scripts/start_camera.sh
```

该脚本读取 `/etc/kuavo.conf` 并导出腕部相机序列号；单独 roslaunch 曾因 `CAMERA_LEFT` 未设置而失败。本文不要求重启机器人或运控；相机已有正常发布时跳过启动步骤。

## 5. 终端 A：常驻加载 Qwen

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
CUDA_VISIBLE_DEVICES=0 \
  /home/kuavo/miniforge3/envs/qwen35/bin/python -u -m vlm_test.qwen_service \
  --precision bf16
```

等到：

```text
Qwen ready: http://127.0.0.1:5560
```

回车或保持终端开启即可保持权重；`q` / `quit` / `exit` 或 Ctrl+C 关闭。服务加载一次，后续每次 Demo 重用，不保留对话历史，不导入机器人控制接口。

可在另一个终端只读查看服务声明的模型与精度：

```bash
curl --max-time 5 http://127.0.0.1:5560/metadata
```

`--precision bf16` 可改为BF16加载，但须同时把 Demo 的 `vlm_precision` 改为 `bf16`，关闭旧 Qwen 后重新加载。客户端要求精度和模型路径匹配，配置变化不会自动改变已经加载的模型。NF4 不保证比 BF16 更快，比较时应固定 GPU、输入、Prompt、输出限制并测量延迟与准确率。

GPU 说明：常驻 Qwen 的卡由本终端的 `CUDA_VISIBLE_DEVICES` 指定；Demo YAML 的 `vlm_gpu` 不能把已经加载的 Qwen 移到另一张卡。

## 6. 终端 B：常驻加载 Normal / Recovery checkpoint

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
python -u -m vlm_test.skill_service
```

默认读取 `configs/deploy/lingbot_skill_demo.yaml`，目前 `vla_gpu: "0"`。如需覆盖为GPU1，可显式指定：

```bash
python -u -m vlm_test.skill_service --gpu 1
```

以上两条选择一条执行，不要同时启动两份。等到：

```text
normal: server_ready
front: server_ready
multi: server_ready
right: server_ready
Skills ready
```

- 保持终端开启或回车：保留权重。
- `q` / `quit` / `exit`、Ctrl+C：关闭四个模型 server。先结束正在运行的 Demo。
- 加载只做模型初始化和 metadata 查询，不构造机器人环境，不执行机器人动作。
- `outputs/skill_servers/current.json` 保存端口对应的 checkpoint/config/norm、日志目录、GPU和私有令牌。不要公开完整文件。
- 服务进程持有 owner lock；Demo 持有 client lock，一套常驻服务只允许一个 Demo 客户端占用。
- 端口5557/5558/5559/5561需空闲，Qwen使用5560；旧5555服务不会被本脚本自动结束，但可能占用显存。

## 7. 终端 C：配置检查及自动 Demo

```bash
source /opt/ros/noetic/setup.bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
python kuavo_deploy/eval.py
```

按提示输入：

```text
/home/kuavo/jiayi/kuavo_learning_studio/configs/deploy/deploy_lingbot_package.yaml
```

当前入口通过交互式输入读取配置，不要依赖把配置作为 eval.py 位置参数传入。

1. 选择菜单 **10**：检查配置与模型文件路径，不启动模型、不初始化 ROS/机器人、不验证实际服务或实时相机可用性。
2. 常驻服务均 ready、相机与机器人原有部署条件准备完成后，选择菜单 **9**：执行自动 Demo，无额外人工切换确认。
3. Demo 检查当前服务 metadata 与配置匹配，重置技能缓存，启动本次 Passive Monitor。
4. 调用原环境初始化（`env.reset()`），检查相机与状态新鲜度，被动记录双臂稳定初始姿态；此时VLM不提交分类请求。
5. Normal执行，确认本轮左手闭合→开启且有P2/后续阶段证据后授权切换，仅计授权后拍摄的新帧；下一轮P1或新左抓取撤销授权，监测继续。A2前不触发multi/front/right。
6. 服务端 Normal Progress Monitor 必须启用且日志路径匹配；旧服务未启用时需重启 skill_service。历史回退规则改变不需要重新加载权重。

同一 deploy YAML 用于 Normal 与全部 Recovery，不在切换时重新建环境。菜单9使用 Demo 配置中的 `normal_instruction` / `recovery_skills.<类别>.instruction`；菜单2的单技能推理则使用部署配置的 `inference.task_prompt`，两者不要混淆。

直接命令是同一功能的替代入口，不要与 eval.py 中正在执行的任务并行：

```bash
# 仅配置检查
python kuavo_deploy/src/scripts/script_skill_demo.py \
  --config configs/deploy/deploy_lingbot_package.yaml --preflight

# 实际自动执行：操作者准备好后才运行
python kuavo_deploy/src/scripts/script_skill_demo.py \
  --config configs/deploy/deploy_lingbot_package.yaml --execute
```

当前部署 `safety_enabled: true`、`safety_task: package_recovery`；必须保持 client、同步、both、qiangnao 1DOF、frame_alignment=false。启动检查失败会显示具体字段。

当前 `max_episode_steps` 被设为极大的整数，不能把它当作有效的时间限制；Demo 另有600秒配置时限。实际总耗时也受初始化、阻塞RPC、复核等阶段影响，不是硬实时停止保证。需要固定步数实验时自行设置明确的步数；Recovery 动作不消耗 Normal 的步数预算。

### 运行中交互

- `p` / `pause`：暂停/恢复动作提交。
- `s` / `stop`：停止当前 Demo。
- `l` / `log`：查看实时日志。
- `h` / `help`：帮助。

停止提交不等同于底层已经立即停止运动，机器人可能仍在执行上一条目标，不替代硬件急停。不要从另一个控制客户端并发发动作。

## 8. 只测试 VLM：人工摆放，不运行 VLA

只需正常发布头相机和终端A的 Qwen；不运行终端B和菜单9。

```bash
source /opt/ros/noetic/setup.bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python -u -m vlm_test.passive_vlm_monitor \
  --deploy-config configs/deploy/deploy_lingbot_package.yaml \
  --camera-only \
  --qwen-service-url http://127.0.0.1:5560 \
  --precision nf4
```

`VLA=not_monitored` 正常。该模式不读取 VLA 执行日志或 pause/stop信号。按 Ctrl+C 结束 Monitor，常驻 Qwen 保留。默认会读历史 ROI 文件作为审计快照，但不使用旧坐标裁剪、判断或向模型发送第二张参考图。

依次摆放正常平台位置、轻微边角悬出、明确滑入近侧低位、放回平台，每个稳定位置保持几秒，将手移开后对照保存的图片判断效果。不要把程序预测直接当成真实标签。

## 9. 单独测试一个 VLA checkpoint

用于区分“VLM/切换问题”与“技能模型本身问题”。这是有机器人动作的模式，不能与菜单9同时运行。

原有单模型 server 使用 `configs/server/launcher.yaml` 的 `lingbotvla` 配置（通常5555）；核对 checkpoint、对应训练 YAML 和 norm，并确认部署客户端指向该 server。

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio
CUDA_VISIBLE_DEVICES=1 python kuavo_server/launch.py lingbotvla \
  --config configs/server/launcher.yaml
```

等单模型服务初始化完成，再在加载ROS的另一个终端运行 `eval.py`，输入同一 deploy YAML，选择菜单 **2**（原 Normal/单技能推理入口）。此时不按 VLM 自动切换。菜单2的技能取决于该 server 实际加载的 checkpoint，而不取决于菜单名称或本地 `pretrained_path`。

单测 Recovery 时使用与训练相同的任务文本，并检查真实机器人姿态/画面是否处于演示分布。不要伪造输入state或自动把机器人强行设为训练姿态来掩盖偏差。单模型5555和四技能5557/5558/5559/5561是两套加载流程。

## 10. VLM 的输入、Prompt 与时效

实际 Prompt：`vlm_test/prompts/package_three_recoveries_platform_relative_v7.json` 中的 `skill_prompt`，不是整个JSON元数据。可只读打印：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('vlm_test/prompts/package_three_recoveries_platform_relative_v7.json')
print(json.loads(p.read_text())['skill_prompt'])
PY
```

- 单张当前 RGB，默认缩到宽640、高度按比例且取偶数；保存模型实际输入PNG。不是视频窗口，没有多帧历史。
- 每秒尝试采样，上一轮没结束则跳过，不排队；实际有效判断频率可能低于1Hz。
- 禁用 thinking，greedy，**最多1个新token**；只在经本地tokenizer验证的4个token中选择：`normal/front/multi/right`，不输出JSON。内部日志仍以 `parsed: {"skill":"..."}` 记录，模型原始输出是单词。
- 每帧重新辨认黄色平台及机器人近侧前缘，不使用固定ROI、不只看白色运单。
- 主体和普通抓取位置仍在平台上的轻微边角悬出为 normal；主体/普通抓取区域明显滑入近侧较低位置为 recovery，不要求掉到地面。
- `multi`：当前黄色平台顶面上两个或更多独立包裹，包括重叠/堆放；只统计平台上的主体，不统计供料区、右篮或全桌总数。训练只覆盖两个，更多包裹尚未验证。
- `front`：主体滑到当前平台物理近侧前缘之外、紧邻平台的较低区域；不是图像下方任意包裹。
- `right`：主体偏到当前平台物理右侧边缘外紧邻的白桌面，且在右篮之外；不是图像右半部或远处桌面任意包裹。
- `normal`：无上述平台相关明确信号，包括允许的轻微悬出、供料区和篮内包裹。每帧重新定位平台，不使用固定ROI。
- 多种失败同时清晰存在时，Prompt约定 `multi > front > right`，先清台再拾回；这是初始路由约定，尚未做混合故障实机验证。
- 人手靠近、机器人是否运动/VLA是否运行本身不决定分类；遮挡不自动等于滑落。
- 模型判断的是当前包裹位置，不是动作完成证明。参考图片不作为额外模型输入。

| 参数 | 当前值 | 含义 |
|---|---:|---|
| Monitor采样周期 | 1秒 | 忙时跳过 |
| Monitor输入帧最大年龄 | 0.5秒 | 使用header和接收时钟校验 |
| `max_vlm_result_age` | 1.5秒 | 以输入帧时间而非只以完成时间计龄 |
| `max_observation_age` | 0.5秒 | VLA图像、关节、手部数据最新年龄 |
| `recovery_hits` / `normal_hits` | 3 / 3 | 不同有效帧的连续同一类别票数；front→multi→right不累计 |
| `max_vote_gap_seconds` | 2.5秒 | 相邻有效判断的图像时间戳间隔上限 |

重复读取同一结果不会增票；相反标签、无效输出或拒绝的旧结果会打断计数，间隔过长重新计数。旧结果过期不回退为 normal。

### 10.1 正常抓取被误判multi的修订与离线回放

2026-11-09会话 `outputs/skill_demo/20261109T152129_315766Z` 中，平台上一个蓝色包裹在右手进入抓取后被连续判为multi，触发了不必要的切换。操作者将该过程标记为正常；输入图片审计显示没有可识别的第二个包裹主体。只能确认误报发生于手部接触/遮挡、包裹形变阶段，无法从单token输出确定模型内部把什么当成第二个包裹。

v6加入了第二个独立包裹主体的可见证据要求；当前v7保留该要求，并将三类异常统一绑定黄色平台顶面、近侧前缘和右侧边缘。机械手、白色运单、蓝白两块材质、单包裹折叠/分叉都不计作第二个包裹。不能因为有手就一律判normal：真正的双包裹重叠仍需multi。输出token、采样频率与控制器投票规则保持原有实现；front/right的方向必须相对于当前平台，不按图像左右或任意桌面包裹判断。

本次从v5换到v6仅需停止并重新启动Demo/Monitor；不必重载已经支持四分类协议的Qwen或VLA。不要把修改Prompt当作已经证明准确率改善。

回放样例清单位于 `vlm_test/fixtures/multi_grasp_regression.json`，包含本次5张normal与训练数据3张multi，引用原始只读本地文件。它是小型定向回归集，不是独立测试集。先只检查输入，不请求模型：

```bash
/home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.evaluate_multiskill_prompt --check-only
```

以下两条命令会请求已运行的Qwen服务进行离线推理，不连接ROS/VLA或提交机器人动作。先结束正在使用该Qwen的Demo/Monitor，避免忙请求和资源竞争；服务precision为bf16时加 `--precision bf16`。

```bash
# 旧Prompt对照；每次产生独立结果目录，不覆盖旧结果
/home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.evaluate_multiskill_prompt \
  --prompt vlm_test/prompts/package_three_recoveries_v5.json

# 当前Prompt
/home/kuavo/miniforge3/envs/qwen35/bin/python -m vlm_test.evaluate_multiskill_prompt \
  --prompt vlm_test/prompts/package_three_recoveries_platform_relative_v7.json
```

结果写入 `outputs/multiskill_prompt_eval/<UTC时间>/results.json`，包含每张图的truth/prediction/raw、错误、耗时和multi Precision/Recall。无效推理单独记录，不默认normal；这套回放不会被控制器当作实时监控事件读取。本次开发只执行了check-only与逻辑测试，未运行上述模型对照。

## 11. 技能进入、执行与退出

### 11.1 Normal → Recovery

1. 本轮先到达A2代理状态：左手闭合→开启的真实反馈周期，以及绑定观测的P2或后续阶段证据。此前Qwen持续分类并记录，但不累积切换票数。
2. 记录 `A2_OBSERVED_VLM_ENABLED`，清空旧票，只接收开启后拍摄的新帧。`WAITING_FOR_POST_A2_VLM` 期间不提交新动作，得到稳定新判断后记录 `POST_A2_VLM_READY`。
3. 连续3次同类新鲜multi/front/right确认切换，停止Normal并清缓存；不再继续左臂寻找未来锚点。
4. 根据真实反馈停稳，清空旧票，`VERIFY_SWITCH` 再使用停止后新帧。3次normal取消；3次同类失败进入对应技能入口；不稳定最多等60秒。
5. front关闭旧bag右臂预定位，与multi/right共用历史锚点入口和返回。
6. front/multi/right以停止Normal前的时刻为截止点，左右臂分别找自己最近一次运动之前的稳定张手窗口，记录 `anchor_pair_selected`。两个目标的源时刻可以不同。
7. `ANCHOR_ROLLBACK` 逐臂直接限速插值；已在目标附近的手臂保持。不会反向播放历史轨迹，也不回放夹爪动作。
8. 保存实际到位后的双臂接续快照，`RECOVERY_HISTORY_ENTRY_READY` 后重新确认新鲜场景和实际姿态，再进入 `RECOVERING`。缺少任一所需目标、持物或检查失败会退出。
9. 本次真正进入Recovery才增加次数，最多3次；切换不调用env.reset()。

### 11.2 front入口已统一

当前 `front.use_right_arm_entry: false`，`recovery_right_arm_entry.enabled: false`。
front与multi/right都从本次历史反馈和已执行action命令中筛选双臂各自的稳定张手锚点，直接插值过去。
退出时同样返回保存的双臂接续姿态，再检查Normal的P2a/P3进度。
旧bag入口参数保留供历史审计，当前Demo不会读取bag或执行该入口。
锚点表示历史静止张手候选，不保证属于训练入口分布或具备视觉确认的空位语义。

### 11.3 Recovery完成 → Normal或下一个Recovery

1. 三种Recovery共用同一退出门槛。Recovery开始后，先观察对应手张开基线，再等待本次有效闭合；初始张手、启动前已闭合和任何短暂normal都不算完成。front/multi监控左夹爪，right监控右夹爪。
2. 对应手本次已提交的闭合命令≥0.5，实际反馈≥0.25，按不同反馈header时间戳持续≥0.3秒：`grasp_observed`。只发闭合命令而没有反馈闭合，不计数。
3. 随后该手命令与实际反馈均≤0.15，按不同反馈header持续≥0.5秒：`released`，日志记录 `completed_cycles≥1`。同一反馈帧重复轮询不能累计稳定时间。未完成这次闭合→开启，三种技能都不能成功退出。
4. 阶段变化清空旧票，释放后只有连续3次normal或另一种失败类别（当前失败类别已消失），且本次Recovery已执行至少2秒，才停止Recovery进入 `VERIFY_RECOVERY`。执行中的分类波动不会绕过本次抓取—释放周期。
5. 清缓存、停稳，再使用停稳后连续3次normal/另一种失败，且当前手仍张开。
6. 当前启用锚点时，front/multi/right 必须得到normal才继续退出：分别直接插值回保存的双臂接续状态，记录 `NORMAL_ANCHOR_ALIGNMENT`，再确认实测到位和新鲜normal。若是另一类失败，当前实现拒绝跨Recovery交接并退出，不插入Normal动作。
7. 清空Normal缓存后进入 `VERIFY_NORMAL_CONTINUATION`。首个新prefix必须为允许的P2a/P3，才提交其动作；若为P1，立即拒绝。两次不同新观测确认接续，12秒未确认则退出。`NORMAL_RESUMED` 表示控制器已返回Normal，不代表阶段接续已确认；查看后续 `normal_continuation_confirmed`。
8. 仅显式关闭 `task_anchor` 时，保留原逻辑：normal则返回Normal；另一类失败则 `RECOVERY_HANDOFF_PENDING`，经新一轮复核再选择。若下一技能为multi/right且锚点仍开启，必须另外有有效Normal历史，否则拒绝。
9. 再次闭手会撤销当前释放状态。未确认阶段的采样中断不累计稳定时间；已经确认released且当前仍张开时，慢推理间隔不会凭空撤销完成。一次Recovery最多180秒，停止后复核最多60秒。超时、故障、操作者停止仍可中止，但不视为成功恢复或自动返回Normal。

这些阈值是可调的手部动作阶段代理，没有证明物体已被抓住/释放；未完成接触或任务成功标定。若一直waiting_for_grasp，检查当前技能实际使用手的原始预测及真实反馈，不直接降低阈值把失败判成成功。

### 11.4 双臂独立稳定锚点与直接插值

无需固定catalog。Normal记录90秒历史；左右臂分别选各自最近运动前的稳定张手窗口，源时刻可以不同。窗口≥0.3秒，单臂速度≤0.05rad/s、关节变化≤0.015rad，样本间隔≤0.3秒。速度用至少50ms跨度计算，降低高频编码器噪声影响。

锚点选择不再限定“左臂P2a以后、右臂P1/P2”；Progress用于A2门控及Normal接续检查。一次插值只移动一臂，另一臂保持；两臂均需要移动时依次执行。目标直接来自buffer，不遍历历史轨迹点。单次整体目标位移上限2.0rad/关节，速度0.25rad/s、加速度0.5rad/s²，仍经过现有SafetySupervisor和实测到位检查。

| 技能 | 入口 | 恢复后 |
|---|---|---|
| multi | 左右臂独立选择稳定点并直接插值，左臂优先 | 直接返回保存的双臂状态，Normal检查P2a/P3 |
| right | 左右臂独立选择稳定点并直接插值，右臂优先 | 同上 |
| front | A2后授权切换，双臂独立历史锚点插值 | 直接插值返回接续姿态，检查P2a/P3 |

持物时不会强制张手回退；稳定/张手只是空闲代理。不同历史姿态组合以及直接插值不具备环境碰撞保证，需实机验证。算法与日志详见report14。

### 11.5 监控不可用和其他退出

| 情况 | 当前处理 |
|---|---|
| 超过3秒无有效VLM判断 | `WAITING_FOR_VLM`，停止新动作、清缓存，最多等15秒 |
| 等到连续3次新鲜有效normal/recovery | `VLM_AVAILABLE`，重新评估当前技能、重新推理；丢弃暂停前的动作 |
| 15秒仍未恢复稳定判断 | 超时退出 |
| 某次切换场景判断不稳定 | 最多等待60秒，不自动把未知当normal |
| front右臂未到位/左臂漂移 | 入口终止，不执行Recovery |
| A2尚未确认 | 持续VLM分类并保存，不计切换票、不触发三种Recovery；Normal继续原流程 |
| front/multi/right缺少所需独立锚点或直接插值检查失败 | 拒绝切换并退出，不继续Normal来制造锚点 |
| 直接插值回退/返回时暂停、VLM过期、反馈过期或未到位 | 终止过渡，不从暂停点跳步继续 |
| Normal接续首个prefix为P1，或12秒未确认预期process | 拒绝相应动作并退出 |
| 动作/反馈无效或过期、服务/RPC故障、Safety拒绝 | 退出并记录fault |
| Normal步数预算/环境done | `DEMO_STEP_LIMIT_OR_ENV_DONE`，不等于任务成功 |
| Recovery180秒/次数上限/Demo配置总时限 | 退出 |
| 操作者停止 | 停止提交动作，清理本次客户端/Monitor，常驻权重保留 |

RPC接收超时当前15000ms，执行中的同步RPC可能延迟上层检查/响应；这些超时不是硬件急停保证。暂停/等待的时间也可能消耗技能或Demo的墙钟时限。

multi训练的右臂、right训练的左臂都接近固定姿态，但各自与front参考不同。目前multi/right使用本次历史的独立稳定目标直接插值，不伪造state，也不要求固定参考入口。历史空闲姿态仍不保证落在Recovery训练分布内；模型效果和接续效果需实际验证。

SafetySupervisor当前检查有限数值/维度、初始目标偏差、相邻命令变化和命令跟踪偏差；Normal与Recovery共用 `package_recovery` profile。它不是碰撞检测、力控或完整硬件安全系统。不要因为模型没有产生抓取动作而关闭此保护。

## 12. 日志、图片和状态查询

所有会话目录名以 **UTC（Z）** 命名；终端logger通常使用主机本地时间。柏林冬令时UTC+1，夏令时UTC+2，跨日期比较时使用事件UTC时间/Unix时间，不固定加一小时。

### 12.1 各类日志的实际位置

```text
outputs/skill_servers/<UTC时间>/
  normal_server.log          # Normal checkpoint加载日志
  front_server.log           # front checkpoint加载日志
  multi_server.log           # multi checkpoint加载日志
  right_server.log           # right checkpoint加载日志
  decisions.jsonl            # 常驻服务启动/就绪事件

outputs/skill_demo/<UTC时间>/
  settings.json              # 本次Demo配置快照
  decisions.jsonl            # 状态、VLM票数、动作、双臂独立目标/直接插值/接续、故障与结束
  vlm_monitor.log            # 本次Monitor的stdout/stderr
  monitor/<UTC会话>/
    session.json             # Prompt正文、相机、模型精度、时效、resize等
    events.jsonl             # 每次判断的输入图片、header、原始输出、解析、耗时与是否接受
    latest_status.json       # 当前呈现状态（文件名以实际目录为准）
    monitor.log
    images/*.png             # 模型实际输入图像

outputs/progress_monitor/package_normal.jsonl
                              # Normal观测绑定的process预测，每个新chunk一次

outputs/passive_vlm_monitor/<UTC会话>/
  ...                       # 单独Monitor/camera-only/probe日志

log/kuavo_deploy/kuavo_deploy.log
                              # eval.py当前任务合并日志，每次任务启动可能覆盖
```

常驻模式下 checkpoint 加载日志在 `outputs/skill_servers/`，不在每个 `skill_demo` 目录重复生成。Qwen常驻加载信息在终端A；需要永久保存时可由操作者用终端日志功能保存。不要分享包含令牌的current.json。

### 12.2 查询最新Demo状态（只读，不触发动作）

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
python - <<'PY'
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
runs = [p for p in Path('outputs/skill_demo').iterdir() if p.is_dir()]
if not runs:
    raise SystemExit('没有Demo会话')
run = max(runs, key=lambda p: p.name)
rows = []
for line in (run / 'decisions.jsonl').open():
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        pass  # 可能正在写最后一行
print('会话:', run)
for kind in ['state', 'action_submission', 'recovery_gripper_stage', 'fault', 'stopped', 'finished']:
    items = [r for r in rows if r['event'] == kind]
    if items:
        r = items[-1]
        stamp = datetime.fromtimestamp(r['wall_s'], ZoneInfo('Europe/Berlin')).isoformat()
        print(stamp, {k: v for k, v in r.items()
                      if k not in ['action', 'trigger', 'evidence', 'wall_s', 'mono_s']})
PY
```

最后的 `action_submission.active_skill` 表示最后提交的技能；如果其后已有fault/finished，它不代表当前仍在运行。单条VLM recovery也不代表已执行技能，需查 `RECOVERING` 和对应动作。控制器状态通过不等于人工确认任务成功。

### 12.3 实时看日志

```bash
tail -f log/kuavo_deploy/kuavo_deploy.log
```

指定会话时，将目录换成实际运行目录：

```bash
tail -f outputs/skill_demo/<UTC时间>/decisions.jsonl
# checkpoint加载
tail -f outputs/skill_servers/<UTC时间>/normal_server.log \
         outputs/skill_servers/<UTC时间>/recovery_server.log
```

`<UTC时间>` 是占位符，替换后再执行；它不是可直接复制的目录名。

### 12.4 对照图片检查VLM

在 `monitor/<会话>/events.jsonl` 找 `event=judgment`，使用该行：

- `input_image`：对应本次送给模型的PNG；不要用另一秒的截图解释该判断。
- `frame.stamp_s` / `stamp_ns`：相机采集时间。
- `completed_at_utc` / `completed_ros_s`：推理完成时间。
- `raw_output` / `parsed`：模型原始文本与解析结果（新协议raw为单词，parsed为内部JSON）。
- `status` / `accepted_current`：是否通过时效/格式检查。看到了normal文本但结果被拒绝时，不计入控制器投票。
- `timing` 与 `worker_total_seconds`：模型生成与整个worker耗时；端到端还需要结合采集和完成时间。

Monitor的输出本身不执行动作；它曾使用过record-only提示语。实际技能切换看Demo的 `decisions.jsonl`。

### 12.5 右臂误差诊断

`right_arm_entry_feedback` 每约0.5秒记录目标、实测、逐关节误差、worst_joint、容差与剩余等待时间。失败时 `right_arm_entry_timeout` 和fault记录具体关节。稳定偏差不会因为延长等待自然消失；应检查参考、底层跟踪和经过批准的容差。

## 13. 常见问题与处理

| 现象/报错 | 检查和处理 |
|---|---|
| 找不到current.json | 先启动skill_service，等Skills ready；不是创建空文件 |
| Persistent checkpoint configuration differs | 修改配置后旧服务仍加载旧权重；结束Demo并重启skill_service |
| Qwen service configuration mismatch | 模型路径或precision与常驻Qwen不同；核对metadata，按需重载Qwen |
| Address already in use / owner lock | 已有服务占端口或同一manifest被占用，先确认旧进程归属，不启动第二份 |
| missing_header_stamp / clock_domain_mismatch | 检查相机发布端时间域和机器对时；不重写接收时间充当采集时间 |
| stale_before_inference / stale_result | 处理或推理超过时效，检查GPU/CPU负载及最新帧来源；不能把过期预测当当前状态 |
| 三次recovery仍没执行Recovery | 查VERIFY_SWITCH、RIGHT_ARM_PREPOSITIONING和VERIFY_AFTER_RIGHT_ARM_ENTRY，可能还在复核或入口动作；multi/right还要查ANCHOR_ROLLBACK及fault |
| No open stationary arm anchor | 查对应手臂的稳定窗口、张手命令/反馈与历史；不要求特定process，不再继续左臂等待未来锚点 |
| waiting_for_a2 | 正常等待本轮A2，不是相机或Qwen故障；检查左手周期及process日志 |
| Normal restarted P1 / continuation not confirmed | 接续阶段不符合预期；检查保存锚点、现场图片及process预测，关节到位不保证VLA阶段正确 |
| 一直waiting_for_grasp | 查当前技能使用手的命令与反馈；检查模型是否停在接近阶段、图像/task/state是否匹配训练 |
| SafetySupervisor rejected | 查violating_joint_names、delta/limit及跟踪偏差，动作未发送；不要直接关闭安全检查 |
| post-stop normal/release verification failed | 停止后未得到稳定normal/张手，结合原图判断滑落、遮挡或分类抖动 |
| Step200后结束 | 查本次实际deploy的max_episode_steps，旧实验曾设200；与模型加载无关 |
| NumPy 1.x / _ARRAY_API 导入警告 | 历史日志在cv_bridge/NumPy组合中出现过；结合后续是否继续初始化判断，不能把警告单独当成本次退出原因。环境修复应另做依赖对照 |

## 14. 换 checkpoint、改参数及重启范围

| 修改内容 | 下次Demo生效 | 还需重启什么 |
|---|---|---|
| task_anchor历史规则、投票次数、间隔、复核/执行超时、入口容差 | 是 | 重新启动Demo即可 |
| VLM Prompt正文/路径、Normal/Recovery任务文本 | 是 | 重启Demo/Monitor；Qwen与VLA权重可保留 |
| Qwen模型、NF4/BF16、GPU | 配置需匹配 | 先结束Demo，重启Qwen服务，再启动Demo |
| Normal Progress Monitor启用/日志路径 | 是 | 若常驻服务未启用或路径改变，重启skill_service |
| VLA checkpoint、training_config_path、norm、服务horizon等 | 配置需匹配 | 先结束Demo，关闭并重启skill_service |
| 相机源/机器人部署参数 | 需重建客户端读取 | 结束Demo后改配置，确认源；重启Demo，必要时重启发布端 |

改双技能权重时同步更新 `configs/server/lingbot_package_skills.yaml` 中的 checkpoint 与对应 training YAML，不要只改 `configs/server/launcher.yaml`。保持各自norm与训练设置一致。不要覆盖旧checkpoint来让路径看起来不变，否则已加载权重和路径元数据可能不一致。

### 可选：训练与HF导出操作

仅需使用已有checkpoint时跳过本节。这些是昂贵、会写训练输出的操作，由操作者另行启动。

```bash
conda activate lingbotvla
cd /home/kuavo/jiayi/kuavo_learning_studio/kuavo_model/external_models/lingbot-vla
bash train.sh tasks/vla/train_lingbotvla.py \
  configs/vla/task3_failure/kuavo_real_lora_package_below_target_zone.yaml
```

训练的输出目录以该YAML为准。`enable_resume: true` 时再次运行会从同输出目录的可用DCP恢复，不是新实验。当前配置 `save_hf_weights: false`，DCP更新不会自动更换服务里已加载的HF。新对照实验使用独立output_dir，保留旧checkpoint、stats、配置和评测结果。

本次写文档时只读取配置，不运行训练或导出。导出LoRA的命令模板（先确认选中的DCP及其训练配置；输出到不存在的新目录）：

```bash
# 把下面两个路径替换为实际选定的DCP和新导出目录
# 以下变量均为任务专用变量，不修改HOME等系统变量。
recovery_dcp='/absolute/path/to/checkpoints/global_step_SELECTED'
recovery_hf='/absolute/path/to/new_export_directory'

test ! -e "$recovery_hf" && \
python scripts/mereg_dcp_to_hf.py \
  --load-dir "$recovery_dcp" \
  --save-dir "$recovery_hf" \
  --model_assets_dir /media/data/jiayi/outputs/kuavo_lingbotvla/task3_package_lora_failure/package_below_target_zone/vlm_action_bs16_ga1_vs8/model_assets \
  --ckpt-manager dcp \
  --merge-lora
```

脚本名实际为 `mereg_dcp_to_hf.py`。确保导出的safetensors、config.json、lingbotvla_cli.yaml与该DCP对应；脚本会向上查找并复制训练YAML，同输出目录续训期间YAML可能已变化，需要核对出处。修改服务配置后重启skill_service才会加载新导出。

Recovery数据：

```text
/media/data/training_data/task3_package_pick_and_place_failure_lerobot/package_below_target_zone/lerobot
```

此前核对为50条演示、9063帧、10Hz，左手动作包含0～1闭合，arm使用相对state的动作转换；norm与该数据匹配。训练与推理应保持三路图像、状态顺序、task及norm一致。历史审计：`outputs/recovery_training_audit/20261028_recovery_training_audit.md`。

历史审计发现训练loss接收action_is_pad但未屏蔽尾部时间padding；本Pipeline文档不代表该问题已经修复。低训练loss、程序阶段通过或一次闭环日志都不证明泛化成功。改变训练实现后另建实验目录，不混用自动续训结果。

## 15. 关闭顺序与下一轮运行

1. 终端C用 `s` 停止Demo，确认finished；退出eval菜单可用8。
2. 继续测试时保持终端A/B运行，修改允许热重读的配置后重新运行Demo，无需重载模型。
3. 全部结束时，终端B输入q关闭四个VLA server。
4. 终端A输入q关闭Qwen。
5. 相机/运控按机器人原有流程处理，不由本Demo自动重启或关闭。

只停止客户端不关闭常驻权重。若强制杀掉进程，manifest可能残留；文件存在不证明服务活着，Demo仍需RPC校验，锁由进程退出释放。

## 16. 无硬件的代码检查

以下测试不启动ROS/模型/机器人：

```bash
cd /home/kuavo/jiayi/kuavo_learning_studio
/home/kuavo/miniforge3/envs/qwen35/bin/python -m unittest \
  kuavo_deploy.utils.test_skill_demo \
  kuavo_deploy.utils.test_recovery_entry \
  kuavo_deploy.utils.test_task_anchor \
  kuavo_deploy.utils.test_a2_gate \
  vlm_test.test_activation_gate \
  vlm_test.test_qwen_service \
  vlm_test.test_passive_vlm_monitor \
  vlm_test.test_multiskill \
  vlm_test.test_multiskill_controller -q
```

单元测试验证计数、时间边界、手部阶段、入口插值和故障处理等逻辑，不等于实机安全标定、模型动作准确率或任务成功率验证。文档中的流程基于当前代码，不将历史试验全部视作成功。

固定示教初始姿态baseline及命令行切换见 [15_RECOVERY_BAG_INITIAL_BASELINE.md](15_RECOVERY_BAG_INITIAL_BASELINE.md)。该模式不使用Progress Monitor或历史anchor；默认仍为anchor版。

常驻skill_service及Demo自行启动VLA服务时，均按Normal→front→multi→right逐个加载。前一个metadata校验通过并记录server_ready后，才启动下一个。startup_timeout（默认900秒）按每个模型单独计时；失败、超时或取消时不启动后续模型。该改动在下一次服务启动时生效，不自动重启当前服务。

2026-11-12 插值更新：anchor与bag_initial共用的关节插值速度上限改为0.35rad/s，加速度上限0.7rad/s²，到位误差仍为0.04rad。VLM结果过期时中断当前轨迹、不再提交轨迹命令，最多等待monitor_recovery_timeout（当前15秒）取得有效新结果；期间仍检查关节/夹爪反馈、停止和暂停信号。恢复后丢弃旧轨迹，从当前实测姿态重新规划到原目标，不续播旧轨迹点。持续过期则退出；暂停、反馈错误、夹爪闭合或停止不会作为VLM抖动自动重试。日志motion_waiting_for_vlm及motion_replanning_after_vlm含anchor/bag_initial和手臂上下文。插值后的场景复核保持不变。

2026-11-12 插值监控更新：仅插值过程中，使用task_anchor.motion_vlm_loss_timeout=3秒的“有效判断接收更新间隔”作为中断条件，不再因单个判断超过1.5秒立即重规划。Normal/Recovery推理、投票及插值后场景复核仍执行原1.5秒结果有效期，过期标签不用于切换。超过3秒无有效更新时停止轨迹命令，最多等15秒取得新鲜结果后从实测位置重新规划。整个单臂移动及重试期间，另一臂保持本次移动开始时的固定目标，漂移超容差则退出，不更新保持目标追随漂移。相机、关节及夹爪反馈新鲜度检查保持严格。

2026-11-12 最新实现：multi增加示教撤离姿态与0.5秒稳定完成门控，切换插值改为双臂同步（包含anchor返回）。详细规则、参考图片和日志见 [16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md](16_MULTI_WITHDRAWAL_AND_PAIRED_INTERPOLATION.md)，取代此前逐臂说明。

2026-11-12 入口张手更新：确认需要Recovery且Normal已停稳后，若任一夹爪闭合，主动通过现有手部控制接口将双手设为张开，不发送新的臂动作。最多等待5秒，要求双手反馈≤0.15稳定0.3秒；失败、反馈过期、手臂漂移超过0.10rad、暂停或停止均中止。张开后再次用新帧复核场景，若变为normal则取消Recovery，若改类则重选。然后才开始同步插值。pre_recovery_release可关闭该行为；Recovery自己的有效夹爪周期从实际Skill开始后重新计算，入口张手不计作完成。

Multi退出更新：有效松手且场景稳定normal后，最多给模型5秒自主撤离；未到位则重新停稳复核，由控制器插值到最近的已核查撤离参考，右臂保持当前姿态。到位与稳定、新帧normal复核均通过才返回Normal。日志completion_source=controller_assisted区分外部补全，详见report16。

Multi最新退出规则取代此前撤离姿态及控制器补全：有效闭合→开启且连续3次normal后，继续multi 5秒，再停止、停稳复核normal后切回Normal；不匹配末尾姿态，不做补全或multi退出锚点插值。新闭合或明确异常重置窗口。日志multi_exit_grace_started/elapsed，completion_source=timed_grace。

Prompt更新：当前Demo和camera-only默认使用package_three_recoveries_hand_operator_tolerant_v8.json。三种失败及normal均忽略操作人员在场、衣服、身体、手臂及遮挡作为分类线索；人实际移动包裹后仍按新位置判断。right增加黑色机械手指/手掌、腕部线缆和银色前臂描述，强调接近、接触、遮挡不代表已经拿起。保留v7及已有结果；未运行新版本的模型准确率评估。输出仍为normal/front/multi/right单token，优先级不变。重启Demo/Monitor加载新Prompt，常驻Qwen无需重载。

2026-11-12 最新切换投票：right要求最近5次有效、不同输入帧中至少3次为right（须已有5票，最新结果仍须新鲜）；front/multi保留连续3次。窗口在reset、无效结果、观测epoch变化或相邻有效帧间隔超过2.5秒时清空。右侧窗口内旧票是采样历史，不能作为单独当前状态；触发仍要求最新有效结果在1.5秒内。推理返回后的动作提交检查也使用同一触发规则。

取消入口插值前的第二轮VLM分类：原始触发后停止Normal、停稳、必要时主动张手，直接执行对应入口插值；不再运行VERIFY_SWITCH或张手后的分类等待。关节/夹爪反馈、停稳、停止/暂停、插值更新监控等检查保持；插值结束仍清空旧票、用新帧复核并允许取消或改选。入口日志entry_precheck_skipped记录此规则。right插值后复核也使用3/5；Recovery退出的normal判断仍要求连续3次，不因right窗口放宽。multi Prompt和五秒退出流程不变。

2026-11-12 入口决定锁定：front/multi/right在原始投票触发时锁定本次Skill；取消插值后的分类复核、入口改选和normal取消分支。停稳、必要时张手、插值及实测到位后直接进入RECOVERING。VLM继续运行，但入口期间的normal或其他类别不会取消已选Skill；3秒无有效更新暂停轨迹、反馈限位等健康检查仍保留。开始Recovery时清空旧票，新结果才用于后续退出/交接；夹爪有效周期、multi五秒窗口及退出停稳复核不变。日志recovery_entry_locked和entry_postcheck_skipped记录决策。

2026-11-12 同步插值调度更新：使用单调时钟，以前一次发送起点+周期为下一次最早发送时刻，先完成反馈/规划，再只等待剩余时间。不固定叠加10ms，不跳过点，也不因超时突发追赶；发送或检查慢时允许轨迹延长。发送前再次检查停止/暂停/VLM。普通paired_motion_command日志降为约10Hz（首末点必记），控制点仍逐点发送。paired_motion_trajectory_finished记录planned_seconds和command_seconds；paired_motion_arrived另记录arrival_wait_seconds和total_seconds。共享插值上限改为0.40rad/s、0.8rad/s²，其余到位容差及稳定等待不变。实际总时间仍包括反馈到位等待，不保证等于规划时间。

反馈时序修正：观测检查及过渡保持在锁内先捕获反馈时间戳，释放锁后才读取当前ROS时间比较；同步插值反馈也先捕获关节/手部数据再比较当前时间。避免线程等待期间新反馈被拿来与旧now比较而误报未来。未来容差仍50ms、过期阈值仍0.5秒，真实越界仍停止；错误打印stamp、ros_now、age_seconds和阈值。插值读取仅复制最后一条反馈，避免每次复制完整历史缓冲。

最新投票更新：multi与right均改为最近5次有效不同帧中至少3次命中（须有5票，最新结果仍新鲜）；front保持连续3次。无效、过期、间隙、重复帧和重置的原规则不变。multi的有效夹爪周期、normal连续3次与五秒退出窗口不变。

最新调整：multi/right触发均为最近3个有效不同输入帧中至少2次命中，需有完整3票；front仍连续3次。最新结果有效期、窗口重置规则和所有退出条件不变。此项取代此前5选3。

当前Prompt为package_three_recoveries_support_surface_v9.json（保留v8）：front主体仍平放平台、仅少量前缘边角悬出为normal；right必须完全离开平台顶部、由右侧白桌面支撑，允许靠平台竖直侧面，不要求留缝；仍部分由平台顶部支撑的右侧悬出不判right。所有标签共用黑色手指/手掌、银灰前臂和线缆描述，视觉重叠、触碰或接近不等于抓持搬运。Demo和camera-only默认均更新，输出协议、投票、控制不变。right定义收窄，旧标签和指标需要复核，尚无新模型准确率评估。

当前Prompt为package_three_recoveries_main_body_support_v10.json：right主体位于右侧白桌面即可，允许角/边缘仍搭在黄色平台上或包裹靠着平台侧面；主体仍在黄色平台顶部、只有边角悬出为normal。取代v9完全离开平台顶部的条件；front、multi、投票及控制流程不变，v9保留。未运行模型准确率评估。


### 2026-11-12 当前部署Prompt

Demo的`vlm_prompt`与独立Monitor默认均为`vlm_test/prompts/v11_side_table_example.json`。单帧输入，无参考图；输出仍为normal/front/multi/right。重启Demo或Monitor生效，不需重载常驻Qwen。旧Prompt和离线结果保留。

当前v11已整理为revision v11.1_shared_occlusion_main_body，恢复所有场景的手臂/操作人员说明，保留right侧桌面文字正例，明确主体支撑面、边缘搭平台允许且无需空平台。旧v11按哈希保留。当前语义与验证边界详见 [17_V11_PROMPT_CONTRACT.md](17_V11_PROMPT_CONTRACT.md)。本次未运行模型准确率评估。

## 2026-11-13 当前入口更新

Recovery入口默认 `approach_center`：以各任务全部示教episode等权计算approach中段14维分布，插值到中心附近的实测姿态，再启动Recovery。取消在线A-H选择；VLM仅做原有异常监控。详见 `report/19_APPROACH_CENTER_ENTRY.md`。multi成功五秒后的退出目标仍是部署go_bag_path最后一条/kuavo_arm_traj。

2026-11-13：multi退出目标改为Normal早期右手approach姿态（左手空闲，右手离包裹仍较远），取episode30/frame155。成功三秒及停后复核后同步插值、到位再继续Normal；详情见 `report/20_MULTI_NORMAL_EARLY_APPROACH_HANDOFF.md`。

2026-11-16：启用transition_safety，multi使用双手张开后新帧投票；停止Normal后与入场后均复核，异常消失则取消、改类则限次重选。无有效抓取15秒后允许停后确认取消/改选，30秒仍无抓取停止。成功退出仍需有效开闭，multi三秒及接续姿态不变。详见report/21_TRANSITION_GUARDS_20261116.md。

### 2026-11-17 multi计数辅助与统一停稳复核（当前规则）

`multi_confirmation.enabled: true`。Monitor对同一张RGB分别执行当前v11四分类和短计数，保存两次原始输出、计数和耗时。模型输出仍为normal/front/multi/right，计数是辅助证据。相机独立测试可加`--count-prompt vlm_test/prompts/package_count_short.json`。

触发候选：最近3张新鲜帧中2张同时为multi且计数>=2。计数或四分类均不能单独触发停止Normal，避免一次误数或标签误报拦停。停止后清缓存、保持固定双臂目标、等停稳，记录`VERIFY_MULTI_STOPPED`并清空旧票。只接受停稳边界之后的3张不同且连续有效源帧。

|复核结果|后续|
|---|---|
|3张中至少2张同时multi且计数>=2，并且双手稳定张开0.5秒|锁定multi，执行原入口检查与插值|
|3张全部normal，或3张四分类与计数均有效但不足2张双路multi|按非multi取消候选、重新推理Normal；不要求松手|
|3张全部front|转为front，执行front原入口检查；不受multi张手门控过滤|
|3张全部right|转为right，执行right原入口检查；不受multi张手门控过滤|
|无新鲜帧、持续冲突或真正无法满足入口条件|保持等待，12秒上限后停止，不默认normal或强行切换|

只有进入multi需要双路证据；取消和转其他类直接由独立有效四分类决定，不因计数缺失阻塞。锁定后入口期间不被单次标签闪动撤销。其他入口/退出、安全检查和独立反例配置保持原行为。

真实退出记录已固定到`vlm_test/fixtures/multi_confirmation/`，包括104111、112818、113429三次；按保存源时间与投票顺序回放，分别在3.10秒、3.15秒、7.27秒得到normal、normal、front，均不再错误等待至12秒。此回放验证投票状态，不是重跑相机或真机。模拟控制器另覆盖确认、持物取消、转front/right、真实冲突超时，检查复核期间无Normal动作提交。

每帧增加一次异步计数请求，开始推理仍检查输入年龄，完成后沿用1.5秒结果过期检查；错误不当作0。历史40张输出融合只证明双证据误报由2降到1、检出仍5/8，并不能保证真机识别率。未运行机器人。

### 2026-11-17 right/front 完成后停止新动作

right/front使用释放型完成契约时，首次有效闭合→稳定开启完成且当前夹爪保持开启，立即进入`VERIFY_RECOVERY`，重置该Skill动作缓存、保持双臂并停稳。不再等待normal投票才停止模型动作；不向模型请求/提交下一条抓取，也不强行改变夹爪。原始夹爪周期检测仍检查指令与真实反馈，初始张手不算完成。

停稳后清空旧票，用新帧完成复核：稳定normal返回Normal；稳定另一异常交给其原入口流程；仍是原异常或证据不稳定则保持，超过既有60秒复核期限停止。不默认成功、不反复抓放。最短执行时间仍在复核出口检查，等待期间不新增模型动作。明确配置为held的持物技能维持原契约；multi的3秒撤离窗口和Normal接续姿态不改。

`recovery_motion_latched`记录停止动作的时刻。真实日志`20261117T114022_011483Z`首次释放后0.400秒又闭手，已固定为`vlm_test/fixtures/recovery_release_regression.json`。回归同时验证视觉结果晚4秒时无新增action_submission，以及初始张手/未完成闭合/反馈闭合不能触发完成。此更新未经真机验证。

2026-11-17用户明确选择multi二元规则：有效3帧不满足双路2/3即非multi，不再因multi/计数不一致等待12秒。稳定front/right仍按其类别路由；缺帧、过期或没有足够有效推理结果不当作normal。此取舍可能增加multi漏检，属于用户选择的触发规则。
