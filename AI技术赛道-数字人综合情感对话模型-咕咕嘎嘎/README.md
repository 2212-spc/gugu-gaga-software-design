# AI技术赛道 · 数字人综合情感陪伴对话模型 —— 专家评审材料

| 文件 | 对应评审项 |
|---|---|
| 方案与实验报告.md | 技术方案（10 分）：赛题分析、隐藏问题、任务形式化、方法、全部实验与结论 |
| code/ | 代码（10 分）：数据构建、训练（train.py）、评测、模型合并（build_model.py）、分析脚本 |
| 复现说明.md | 代码：从原始数据到提交模型的完整复现命令 |
| 训练与调优记录/ | 平台训练/调优记录（10 分）：每次训练的配置与逐步日志、每个检查点的评测指标、配对 bootstrap、时延测试、最终管线运行记录 |
| 部署与提交指南.md | 推理入口的修改说明与部署方式 |

提交的推理入口位于 `/root/participant`（`bash /root/participant/start.sh TEST_FILE RESULT_DIR`），模型为 `/root/participant/model`（Qwen3-8B + LoRA 合并后的 BF16 权重，sha256 见 `/root/participant/v1_model.sha256`）。
