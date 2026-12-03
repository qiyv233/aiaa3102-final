# AIAA 3102 项目与复现

- [代码、两个可加载的模型及环境配置](AIAA3102-SuperAgent/README.md)，进入该目录运行 python -B main.py verify。
- [课程要求与评分表](AIAA3102-SuperAgent/course/)、[英文报告](AIAA3102-SuperAgent/report.pdf)、[LaTeX 和 Overleaf 源码](report/)、[课堂展示](presentation/)。
- [双题完整重训的公开预测、模型、分折证据、回执与账本摘录](运行记录/20261203-185802-750756/)。usage-export.json 为本机 SQLite 调用账本逐行导出，训练过程中会另建 SQLite 库。报告使用的验证指标见 [confidence.json](AIAA3102-SuperAgent/evidence/confidence.json)。
- [项目使用的两类 AI](AIAA3102-SuperAgent/AI_USAGE.md)。每道题的三轮校园规划均有付费回执和四折成绩。此快照的课程指定测试仍封存。

## 用自己的课程文件运行演示

在本机创建 课程数据 文件夹，将课程原包命名为 final_project_tasks.zip 放进去，并将其原样解压到同一文件夹，得到 final_project_tasks 子目录。进入本目录，用配置好的 Python 3.11 环境运行。按 Agent README 安装依赖、下载并核验 Qwen 权重、构建校园助手并在当前 Windows 用户下配置自己的凭据。将 CampusApi.exe 和生成的 encoder.json 放在本目录下的 本机运行 文件夹中。然后执行：

~~~powershell
.\aiaa3102final.cmd --verify
.\aiaa3102final.cmd
~~~

首条命令核验课程原包及程序文件，第二条会产生新的训练、校园请求和本地计费记录，完成后只评分公开验证。已有结果可直接查看，无需重新调用 API。runtime.json 的 package_sha256 标识本次已记录实验所用的原始本地归档；当前发布的源码与清单见 AIAA3102-SuperAgent。正式评测应按 Agent README 单独配置历史费率，训练及预测都使用 --course-accounting 并共用同一账本。课程原始数据、用户凭据和可重新获得的编码器权重由运行者本地准备。

陌生任务从 AIAA3102-SuperAgent 目录使用 main.py solve 和 main.py predict，按新题发布的格式与指标导出预测。桌面双题演示入口固定运行两道已发布题。
