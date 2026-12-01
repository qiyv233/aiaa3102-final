# aiaa3102 final

AIAA 3102 期末项目。我们用同一个分类 Agent 处理表格、文本和图像任务，并按题目给定的指标自动选择模型。

[最终版项目简报](docs/final-project-brief.md)汇总两道课程题的成绩、完整运行流程、公开数据实测及交付核验。[下载最终版整合包](https://github.com/qiyv233/aiaa3102-final/raw/refs/heads/final-delivery/deliverables/AIAA3102-Final-Integrated.zip)

11.30 版的正式交付包含冻结源码、两道课程题的锁定模型、正式测试结果、预测和运行日志。[最终交付 ZIP](deliverables/AIAA3102-final-submission.zip) · [正式报告](report.pdf)

- [课程项目要求原文](课程项目要求.md)包含任务、评分比例、预算、提交材料和时间安排。
- [推荐方案与验证简报（Word）](AIAA3102推荐方案与验证简报.docx)总结了现有结果、研究方法和三个可并行开展的方向。
- [完整组员分享包](https://github.com/qiyv233/aiaa3102-final/releases/tag/v1.0.0)包含已训练模型、离线权重和原始归档。下载 Release 中的 `aiaa3102-final-full.zip`，解压后进入“组员分享”目录，即可按下文重放模型或从原始数据复现全部实验。

仓库直接提供代码、整理后的示例、实验日志和预测。下文的首次表格训练可在克隆后直接运行。涉及历史模型、图像权重或原始归档的命令请在完整分享包中运行。文件校验清单对应完整包内的文件。

课程实测与当前入口见下方“整合版与课程任务”。早期组会材料见《AIAA3102推荐方案与验证简报.docx》。本包是组会与开发材料。42 次本轮验证都有预测、逐候选日志和最终模型；另外保留了上一版 18 次对照的评分依据。三条研究方向和验收方式见简报第 3 页，成员可以自由认领。

## 第一次运行

在本目录打开 PowerShell，使用 64 位 Python 3.11。下面的命令均使用相对路径。首次安装依赖需要网络，随后的表格和文本实验可以离线运行。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r Agent/requirements.txt
& $py Agent/agent.py run --task 验证/bank/task-113.json --pool reviewed --strategy rule --seconds 180 --out runs/bank01
& $py Agent/agent.py predict --model runs/bank01/model.joblib --input 验证/bank/test.csv --output runs/bank01/replay.csv
Get-FileHash runs/bank01/predictions.csv,runs/bank01/replay.csv
```

两个哈希应相同。重新训练时换一个新的输出目录。文本可换为 `验证/movies/task-113.json`，图像可换为 `验证/cifar/task-113.json`。已有结果在对应任务的 `113-reviewed-rule` 中。运行 `Agent/start.py table` 也可以练习读入、训练与模型重放。使用推荐策略时显式传 `--pool reviewed --strategy rule`，三次候选尝试为默认上限。

## 整合版与课程任务

从仓库根目录运行。需要 64 位 Python 3.11，以及课程单独发放的 `final_project_tasks.zip`。训练阶段由 Agent 从 README 和训练文件识别目标、输入和指标，在训练分组上比较候选，确认后用全量训练数据拟合。两题的文件读取记录、选模理由、模型和逐行预测都保存在所指定的目录。

~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r Agent/requirements.txt
$archive = Read-Host '课程 ZIP 的完整路径'
foreach ($task in 'headline','coupon') {
    & $py run_course.py train $task --data $archive --runs runs/final
    if ($LASTEXITCODE -ne 0) { throw "训练中止 $task" }
    & $py run_course.py validate $task --data $archive --runs runs/final
    if ($LASTEXITCODE -ne 0) { throw "验证中止 $task" }
}
~~~

标题按共享标题组成的连通组划分。纯词/字符 TF-IDF、带写作风格的混合模型及其概率平均，都可以用相同训练分组比较。优惠券按完整相同输入分组；出现重复属性组合时，Agent 可尝试结合属性、场景和券种的模型。模型替换要求四折总体准确率提升至少 0.5 个百分点、至少三折获胜，并在训练内另留的确认集再提升至少 0.5 个百分点。

只需预测时，可输入 CSV 或指向 ZIP 中的输入成员。两个课程模型都支持从同一个入口重放，输出标签和各类概率。下面用验证特征示例。

~~~powershell
& $py Agent/agent.py predict --model runs/final/coupon/model.joblib --data $archive --input final_project_tasks/in_vehicle_coupon_recommendation/C_val.npy --output runs/coupon-replay.csv
~~~

正式评测时，已锁定的模型可以通过 `Agent/agent.py validate --split test --data ... --out ...` 对指定测试划分评分。日常训练与验证使用上面的两个命令。旧版 `run --task ... --validation-only` 和旧格式集成模型仍可用于重放分支对照。旧版 `run` 省略 `--validation-only` 会读取任务清单中的测试输入。

对其他分类任务，可先运行 `Agent/agent.py inspect --data 数据目录 --out 新目录` 查看字段和指标依据，再用单独的新目录启动训练。也可直接运行 `Agent/agent.py develop --data 数据目录 --out 新目录 --provider local --strengthen --train-only`。多份 README 共存时用 `--readme` 指定其中一份。训练结果记录在 `result.json`，候选和反馈记录在 `events.jsonl`。可信课程对象数组通过包装命令显式启用。上述命令使用本地规划器。

未知题有无标签测试集时，可以在同一次运行中完成选模和提交文件生成。

~~~powershell
& $py Agent/agent.py develop --data "题包.zip" --out runs/unseen --provider local --strengthen --submit
~~~

`--submit` 锁定模型后读取测试输入，输出 `submission.csv`。程序在题包根目录或测试文件所在目录查找 `sample_submission.csv`、`submission_template.csv` 或 `sample.csv`，也支持任务清单指定的 `submission_template`。模板中的 ID 须与测试输入一一对应，输出沿用模板的列名和行序。单列预测可采用模板指定的标签列名，概率列可用类别名或 `p_类别名`。已保存的分组模型也可以通过 `predict --template 路径` 重放。

[整合取舍、验证成绩和复核命令](integration-review.md)

## 训练侧折外错例诊断

对已有分组选模运行，使用 `ranking.npz` 的折外预测找出基线和候选共同出错的位置。

~~~powershell
& $py studies/oof_diagnostics.py --run runs/final/headline --data $archive --out runs/headline-diagnostics
~~~

工具核对任务清单、训练数据和折外预测的记录。若原运行使用外部清单，请用 `--task` 传入原文件。分组表 `slices.csv` 列出样本数、错误率和共同错例数，`summary.json` 还记录各候选纠正和新增了多少错例。标题对按措辞相似度、预测概率、问号、数字和长度差异分组。逐条明细写入 `baseline-errors.csv` 和 `common-errors.csv`，可用于本地复核。

### 根据成对文本反馈生成候选

`--compose` 从混合成对文本基线开始，根据上一轮训练反馈生成单项改动。可尝试调整风格特征权重、逻辑回归正则强度，或提高弱表现组的训练样本权重。每次改动从原基线出发，日志记录参数、目标分组、表现依据和预期。四折比较及训练确认继续使用 0.5 个百分点的晋级门槛。

~~~powershell
& $py Agent/agent.py develop --data $archive --task tasks/headlines_ctr_clean.json --out runs/compose-headline --provider local --compose --max-actions 3 --train-only
~~~

在成对文本运行中加入 `--review-complements`，可以复核一个在训练反馈折某组修正数大于新增错例数的候选。该候选只在目标措辞组接管预测，其他样本沿用基线。复核名额独立于生成候选的轮数上限，使用原分组四折和训练确认规则。日志记录纠正数、新增错例数、被选中的组和最终决定。

要比较候选顺序，分别用 `--compose-control fixed` 和 `--compose-control feedback` 运行上面的本地命令，将两组的 `--max-actions` 都设为 `2`，并指定各自的输出目录。两组都用相同的基线反馈锁定三个候选的参数。固定顺序依次考虑风格权重、正则强度、分组加权，反馈顺序根据每轮结果比较错误率最高的组与错例最多的组，决定是否优先考虑分组加权。

报告给出两道课程题的指定测试集准确率，模型、预测和两阶段读取记录随最终交付保存。[正式报告](report.pdf) · [AI 工具使用声明](AI_USAGE.md)

分类输入也可以是一列相对图片路径的 CSV。图片路径以 CSV 所在目录为基准；目录及 ZIP 支持相同的训练、验证和预测命令。可运行以下检查，从本地随 scikit-learn 提供的手写数字数据开始，比较两种封装和交叉重放的逐行输出。

~~~powershell
& $py checks/verify_image_archive.py --out runs/digits-archive-check
~~~

## 图像环境

本轮使用 torch 2.5.1+cu121、torchvision 0.20.1+cu121。需要重现图像迁移路线时，按设备选择兼容构建。下面为 CPU 环境示例。已安装合适版本的同学只需设置权重路径。CUDA 与 CPU 的运行时间和浮点结果可能不同。

```powershell
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
$env:AIAA_RESNET18_WEIGHTS = (Resolve-Path weights/resnet18-f37072fd.pth).Path
& $py Agent/agent.py run --task 验证/cifar/task-113.json --pool reviewed --strategy rule --max-trials 3 --seconds 180 --out runs/image01
```

权重用于重新训练。已保存的迁移模型包含冻结编码器，重放需要 torch 和 torchvision。没有图像深度学习依赖时，推荐策略可以试轻量梯度特征。[PyTorch 历史安装指令](https://pytorch.org/get-started/previous-versions/) · [torchvision 权重与预处理](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## 怎样检查证据

| 文件或目录 | 内容 |
| --- | --- |
| 验证/bank、youtube、cifar | 三种既有策略共 27 次。彩色图像另有 3 次迁移专项。每题还有 2 次种子 113 配对复核。summary.json 和 confirmation.json 保存分数、策略、赢家与用时。 |
| 验证/wdbc、movies | 方法冻结后加入的两份整任务，各比较三种策略。independent.json 保存所有结果。 |
| 各次运行目录 | model.joblib、predictions.csv、run.jsonl 与 experiments.jsonl。种子 113 的 12 次验证另存了新进程产生的 replay.csv。 |
| protocol.txt、reviewed-protocol.txt、independent-protocol.txt | 按开发时间先后固定的三份协议。前两步使用过的外层数据属于开发材料。 |
| 历史依据 | 18 次旧对照的预测、重放、模型、留出答案和汇总。audit.json 是独立复算与重叠检查结果。 |
| 历史脚本回归 | 另有 12 次跨来源评论压力测试重跑。用同一正常入口验证旧脚本，并复核约 5∶1 人为训练失衡下的加权收益。 |
| 原始数据、weights、Agent/examples | 新任务的原始归档、预训练权重和以前的独立小示例。训练清单均未指向 evaluation_labels.csv，该文件由外部评分脚本读取。 |
| 文件校验.json | 每项交付文件的 SHA-256，可核对副本是否完整。 |

以下命令会生成新的运行目录。CPU 上整套对照可能比开发机慢。比较时遵循原协议，同题各策略使用同一训练上限、划分和指标。

```powershell
& $py rescore.py 历史依据 验证 audit-check.json
& $py new_tasks.py bank 原始数据 runs/rebuild
& $py new_tasks.py youtube 原始数据 runs/rebuild
& $py new_tasks.py cifar 原始数据 runs/rebuild
& $py check_recommendation.py runs/rebuild bank youtube cifar
& $py independent.py wdbc 原始数据 runs/sealed
& $py independent.py movies 原始数据 runs/sealed
& $py Agent/reviews_study.py Agent/data/sentiment-uci.zip runs/review-stress
```

## 当前开发版的真实在线验证

公开 Wine 三分类任务用 133 条记录训练，另留 45 条评分。DeepSeek 官方接口读取训练反馈后，依据基线在反馈折答对 25/25，选择停止新增试训。程序全量拟合线性模型，提交文件答对 43/45，宏 F1 为 0.95631，重新加载模型得到相同文件。两笔有回执的调用按标准价合计 0.007452 元（含一次截断）。[调用与预测核对记录](evidence/live-wine/results.json) · [英文报告](evidence/live-wine/report.pdf)

开发版模板将输出上限设为 1,536 token。已有配置可单独调整 `max_output`。接口返回空决策时，先按回执结算，再记录可核对的原因并转用本地规划。正式测试评分只允许在同一目录首次写入，已评分的目录会在读取评测输入前停止。独立重评请使用新的锁定运行目录。评分记录附输入数据文件和预测文件的 SHA-256。

## 正式运行和可选规划器

正式的 `develop` 入口支持 accuracy、balanced_accuracy、二分类 F1、macro_f1、micro_f1 和 weighted_f1。二分类 F1 需要题目声明正类。训练使用分组反馈和确认划分，锁定之后才交给独立评分器。计算预算按墙钟时间设置，导出预测另需耗时。需要旧入口的实验指标时见相应脚本。

使用 DeepSeek 前，由组员确认模型快照、课程计价口径及实际平台。按 `Agent/planner.example.json` 配置，环境变量保存密钥。开发实验可在运行方的配置中明确设置 `budget_phase=development`，逐笔记录实际用量。正式运行使用默认值 `evaluation`，相同评价题跨进程共用同一 budget_task_id 和持久账本 AIAA_BUDGET_DB，按课程规定的标准费率执行每题 20 元上限。旧记录保留为 legacy，计入正式额度直到凭证核实其归属；切换阶段不会重置正式额度。未收到用量回执的请求继续占用预留。包内原有 42 次运行均离线。

## 数据及代码来源

- 纸币与视频评论按 UCI 发布数据制备；视频文本做了 Unicode 规范化去重。出处与作者见数据卡。[Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) · [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection)
- CIFAR-10 由 Alex Krizhevsky、Vinod Nair、Geoffrey Hinton 创建。使用 Python 归档，按官方训练与测试分开抽取四类共 1,200 张，原始归档 MD5 为 c58f30108f718f92721af3b95e74349a。[数据主页](https://www.cs.toronto.edu/~kriz/cifar.html)
- WDBC 来自 Wisconsin Diagnostic Breast Cancer 数据，经 scikit-learn 加载。此处只评估公开分类基准。[scikit-learn 数据说明](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- Cornell polarity v2.0 由 Bo Pang 与 Lillian Lee 整理，经 NLTK 分发，保留正负标签，以原始 cv 编号划分。NLTK 数据目录标注 CC BY 4.0。[作者主页](https://www.cs.cornell.edu/people/pabo/movie-review-data/) · [NLTK 数据目录](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml)
- 候选模型使用 scikit-learn、PyTorch 与 torchvision，表格类别特征扩展可选 CatBoost 1.2.8。六篇方法论文及其如何影响设计见简报第 4 页。[scikit-learn](https://github.com/scikit-learn/scikit-learn) · [torchvision](https://github.com/pytorch/vision) · [CatBoost](https://github.com/catboost/catboost)
