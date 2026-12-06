# 23. Package 三类failure统一投票与Recovery状态机

当前正式菜单9启用`failure_policy.enabled: true`，场景判定统一调用`kuavo_deploy/utils/failure_policy.py`。本文件优先于早期报告中的连续3次、multi专用复核和normal后计时描述。

模型仍输出四分类normal/front/multi/right；Monitor另对同一RGB做短计数。最近3张不同、新鲜、时间递增且间隔不超过2.5秒的有效源帧中：

- front至少2票 → front。
- right至少2票 → right。
- multi至少2票且对应两帧计数均>=2 → multi。
- 有效帧没有任何一种failure达到2票 → normal。
- 没有3张有效帧、过期、错误输出，或multi帧计数推理不可用 → unavailable，保持等待，不默认normal。

窗口固定3帧、门槛2票，不要求连续。计数不能独立触发failure；原始四分类为multi但有效计数<2时，该帧不支持multi。

## 状态流程

```mermaid
flowchart TD
    N[Normal执行] --> V{统一三选二场景判断}
    V -->|normal| N
    V -->|unavailable| H[保持姿态 等待有效新帧]
    H --> V
    V -->|front / multi / right| S[停止Normal 清缓存 停稳]
    S --> C{停稳后新帧 同一判定规则}
    C -->|normal| N
    C -->|failure| E[对应Skill原入口与安全检查]
    E --> R[Recovery执行]
    R --> M[有效抓放完成]
    M --> P[停止新动作 停稳并复核]
    P -->|无确认failure| A[需要时回Normal接续姿态]
    A --> N
    P -->|另一failure| E
    P -->|仍是原failure| B{是否还有重试预算}
    B -->|有| E
    B -->|无| X[停止并记录未恢复]
```

Normal中的触发、停稳入口复核、Recovery后的场景、转其他Recovery、接续姿态后的复核都使用同一函数。候选在停稳后被判定为另一类时，走新类的原入口，不能绕过运动或夹爪检查。

right/front完成真实闭合→稳定释放后停止新策略动作，保持姿态等新帧。multi保留3秒撤离窗口，但计时从有效释放开始，不再依赖场景必须先变成normal；窗口期间保持夹爪开启，防止新一轮抓取。随后同样停稳、丢弃旧票并复核。独立零窗口反例入口显式禁用新状态机，行为与原实验隔离。

Recovery复核为normal时，multi保留原Normal接续目标插值；复核为其他failure或需要重试时，直接准备对应Recovery入口，不先执行Normal动作或不必要的Normal接续姿态。

`same_failure_retries: 1`表示一次完整Recovery后同类failure仍被确认，可重新对齐入口重试1次；再次完成仍失败则停止。场景恢复或改类时重置该类的连续重试数。已有总时长、总次数、无有效抓取期限、观测新鲜度、SafetySupervisor和入口限位仍有效。明确配置held的非package持物任务保留原契约。

## 离线验证与限制

四次真实异常退出日志的保存投票流回放结果见`outputs/multi_confirmation_replay/unified_policy_replay.json`：104111、112818、113429、120028分别在停稳后约3.10、3.15、3.18、3.38秒得到normal、normal、front、normal。只回放保存的视觉证据，不冒充机器人或重新推理测试。

模拟控制器覆盖三Skill的完整Normal→Recovery→Normal、multi接续姿态、front→right交接且不插入Normal动作；单元覆盖三选二、无多数为normal、重复/过期/非法帧不计、multi计数支持、同类重试上限。模型识别仍可能漏检；有效证据未确认异常就继续Normal是用户选择的规则，不是任务成功保证。

不启动或重启模型及机器人；重启Demo/Monitor后读取新配置，常驻模型无需重载。
