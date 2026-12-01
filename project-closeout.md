# AIAA3102 项目收尾验收

2026 年 12 月 1 日。项目有可运行的分类 Agent、两题锁定模型、逐行预测、实验日志、报告和 AI 工具声明。复核课程原成绩请使用 [11 月 30 日冻结交付包](deliverables/AIAA3102-final-submission.zip)。本分支在主分支 `df68e87` 上增加预算保护和候选模型；[本次验收数据](evidence/closeout.json)记录新源码的结果。

## 课程要求和预算

每个纳入报告的评测任务分别限 20 元；未公开题适用相同资源限制。按 2026 年 10 月 21 日官方标准输入、输出费率和实际 token 计费。缓存优惠、平台赠额和谷时折扣均不抵扣课程用量，本地部署的合格语言模型也须计量。开发研究单独保留调用记录。两道已发布题的正式运行均使用本地训练规划，语言模型调用与费用均为 0。[课程要求](课程项目要求.md) · [使用声明](AI_USAGE.md)

所选 DeepSeek V4.1 Flash 1017 于 10 月 17 日发布。示例配置使用官方别名 `deepseek-flash`，按每百万输入 2 元、输出 8 元核算。账户在谷时的实际扣款可另记。复跑前应核对官方别名当时对应的模型版本。其他合格模型须依据各自的发布证据和历史标准费率配置。[10 月 17 日官方更新](https://api-docs.deepseek.com/zh-cn/updates/) · [官方人民币价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

正式运行默认使用 evaluation，同题恢复和并发进程共享预算。`--submit` 会拒绝开发阶段配置。余额足够时按真实用量结算；接近上限时可以缩短输出，连安全输入预留和最短回复都无法覆盖时自动继续本地选模。由于托管服务提供的预估输入长度并非计费保证，尾部额度可能剩余。历史调用原始记录保留，已匹配的开发回执和标准价核算独立附记。团队本机两道课程题对应的 208 条历史调用中，200 条确认为开发实验，其余 8 条为早期自主运行。课程冻结包中的实际正式费用可直接从包内两题执行日志核对。

## 综合评价

- **课程成绩。** 冻结标题模型答对 2,217/3,232（68.60%），优惠券模型答对 1,996/2,537（78.68%）。二者均已完成正式运行。评分按班级排名，现有材料无法推算四分位或最终成绩。[冻结报告](report.pdf)
- **自主能力。** 软件能从材料识别目标和指标，按训练反馈尝试候选，用分组折外表现和独立训练确认区决定是否晋级，随后保存并重载模型。此次两个课程任务均只用 README 和训练文件重新训练，新旧运行选中相同的模型家族。序列化模型指纹有差异，不能声称新训练逐字节还原冻结模型。确认区的变化和全量训练输入上的逐行重放记录在验收数据中。
- **迁移能力。** 公共图像验证在目录和 ZIP 两条路径都答对 358/360，两条路径的划分、预测及交叉重放相同。两项公开意图分类覆盖 64 类和 77 类；其验证结果单列在验收数据中。未知课程题的真实得分仍须由冻结版本实际运行后确定。
- **哪些改动有效。** 在 Financial PhraseBank 的 683 条训练确认样本中，加权联合模型把宏平均 F1 从 0.78633 提高到 0.79341，正确数从 579 降至 576。Agent 按题目给定的宏平均 F1 选用加权模型。在此前锁定的 691 条公开留出上，固定加权方案为 0.81908；DS 的提案复用了原基线参数，仅为 0.79809。证据支持加入加权候选，DS 提案留作研发对照。[提示、参数和结果](studies/financial_phrasebank/evidence.json)
- **尚存局限。** 标题预测在两项课程任务中较弱；训练确认结果和正式测试成绩应分别解读。跨来源文本、复杂媒体输入和未发布题的上限尚无充分依据。工程验收覆盖项目支持的入口和代表任务，不等于每个历史研究脚本都已重新训练。

新版与冻结模型在同一批训练输入上重放时，标题的 8,301 个判断及概率均相同；优惠券有 8,092/8,117 个判断一致，25 个不同。优惠券的 2,030 条训练确认样本上，新训练答对 1,559 条，冻结记录为 1,557 条。该差值不能外推为正式测试增益。公开意图识别中，HWU64 答对 969/1,076（90.06%），Banking77 答对 1,398/1,540（90.78%），两者训练与验证之间的规范化文本重叠均为零。

## 复核入口

使用 Python 3.11 及 [依赖清单](Agent/requirements.txt)。以下命令在仓库根目录执行，输出目录需为新目录。

```powershell
python verify_intake.py
python checks/verify_integration.py
python Agent/verify_framework.py
python checks/verify_frozen_delivery.py
python checks/verify_image_archive.py --out runs/public-digits
python run_course.py train headline --data final_project_tasks.zip --runs runs/course-closeout
python run_course.py train coupon --data final_project_tasks.zip --runs runs/course-closeout
python checks/compare_course_replay.py headline --run runs/course-closeout/headline --data final_project_tasks.zip
python checks/compare_course_replay.py coupon --run runs/course-closeout/coupon --data final_project_tasks.zip
python studies/financial_phrasebank/replay.py FinancialPhraseBank-v1.0.zip
```

冻结包校验覆盖全部 1,719 个清单条目、源码、模型、报告和已保存结果的指纹。两道课程重训命令使用文件读取白名单；重放比较只读取训练输入。公开文本复现实验使用固定版本数据，校验来源指纹后复算训练折和封存留出分数。[Financial PhraseBank 数据版本](https://huggingface.co/datasets/takala/financial_phrasebank/tree/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964) · [意图分类复核命令](integration-review.md)
