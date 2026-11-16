# 专家评审材料索引（训练/调优记录）

所有文件均从训练机 `/public/home/xinghanrui/ec2` 原样拷出。训练日志每 20 个优化步记录一次：学习率、梯度范数、各字段平均 NLL（resp=回复、emo=情绪、prof=画像、other=JSON 结构）、吞吐。

## 训练运行（runs/）

| 运行 | 配置 | 作用 | 结果去向 |
|---|---|---|---|
| r1_lf | cfg/r1.json | 主线：labels-first + 字段加权 + 随机情绪顺序/ID，2 epoch | ep2.0 = v1 的标签分支 |
| r3_rf | cfg/r3.json | 消融：官方字段顺序（response-first），其余同 r1；跑到 0.5 epoch | 报告 6.3 |
| r4_aux | cfg/r4.json | 从 r1-ep1 出发，标注点 ∪ 2.1 万条伪标注回复 | v1 的回复分支（报告 6.8） |
| r5_ep3 | cfg/r5.json | 从 r1-ep2 再训第 3 个 epoch | 未采用（报告 6.8） |
| F1_all | cfg/final_all.json | 同 r1 配方，并入 val_hold | v2 的标签分支 |
| F2_all_aux | cfg/F2.json | 同 r4 配方，从 F1-ep1 出发 | v2 的回复分支 |

## 评测（evals/）

- `*/metrics.json`、`*.metrics.log`：val_hold（757 点）上的情绪/画像/BLEU-4/ROUGE-L/BERTScore。命名：`base_hold` 零样本、`prev_hold` 上一版适配器、`r1_ep*`、`r3_ep0.5`、`r4_*`、`r5_*`、`soup_*`、`*_fp8`。
- `*.calib.log`：画像空集校准的 2 折交叉估计。
- `mbr_runs.log`：字段级 MBR 离线分析。
- `*.vs_r1ep2.txt`：与 r1-ep2.0 的按对话配对 bootstrap。
- `lat*.latency.txt`、`*.result/performance_report.json`：走官方 run_inference.py + vLLM serve 的端到端时延（前 100 条）。
- `aux500_*`：未见过的 500 条回复上的回复指标（v2 的替代检查）。

## 数据（data/）

- `selfcheck_input.jsonl` / `selfcheck_refs.jsonl`：val_hold 前 100 条（官方输入格式）及参考答案，用于平台自检。
