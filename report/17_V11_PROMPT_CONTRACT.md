# 17. V11 Prompt 当前约定

当前文件：`vlm_test/prompts/v11_side_table_example.json`，revision=`v11.1_shared_occlusion_main_body`。
Demo配置和camera-only默认均指向该文件。原v11按内容哈希保存在`v11_side_table_example_before_cleanup_2dea437a02ea.json`，历史结果不覆盖。

## 输入与输出

单张当前RGB；例子只有文字，不发送第二张参考图，不使用历史ROI像素判断。输出仅normal/front/multi/right一个token；优先级multi>front>right。投票和控制流程未修改。

## 语义

- 共享描述：黑色关节手指/手掌，银灰色前臂、腕部和线缆不是包裹。视觉上重叠、触碰或遮挡不等于已经抓持、拿起或搬运。
- 所有类别忽略操作人员的身体、衣服、手臂和在场状态作为判别线索。人实际移动包裹后仍按新的可见位置判断；不凭遮挡猜测隐藏包裹、支撑或掉落。
- front保留旧v11原文：主体仍平放平台、仅小边角悬出是normal；主体/正常抓取区明显滑入平台近侧较低区域是front。
- multi保留旧v11原文：两个独立包裹由平台顶部支撑才成立；单袋折叠、标签和夹爪均不算另一件。
- right：主体在紧邻平台右侧的白桌面即成立；角、尖端或窄边仍搭黄色平台、或靠着平台竖直侧面均允许。主体仍在黄色顶部，仅边角悬出是normal。
- right文字正例保留粉色信封沿平台右侧纵放，并适用于蓝袋；明确黄色平台不必为空，避免正例暗示空平台是必要条件。

## 状态与验证边界

`experiment_only=false`和operational_status表示当前配置已启用，不表示识别准确率已通过验证。此次只整理Prompt和元数据，未进行模型推理或机器人运行；不得将旧v11指标当作此次revision的指标。日志已有prompt全文与SHA256，可据此区分同名文件的不同修订。

下一轮对比至少覆盖：front轻微悬出、单个折叠袋、两个重叠袋、right主体在白桌面但边缘搭平台、主体在黄色顶部仅边角悬出、机械手接近/遮挡、操作人员在场与真实移动包裹。图片标签需操作者确认。

上一轮完全退出后重新按9或重启camera-only Monitor读取新Prompt；常驻Qwen/VLA无需重载。运行中的Monitor不会热更新Prompt。
