# 附录 {.unnumbered}

# 附录 A　术语表 {.unnumbered}

| 术语 | 解释 |
|------|------|
| 体系结构风格 | 一类系统的结构样式，规定构件、连接方式和约束，如分层、管道—过滤器 |
| 管道—过滤器 | 数据依次经过一串处理步骤，每一步可单独替换 |
| 原型 | 少数稳定的抽象概念，具体构件都是它们的实例 |
| ADR | 架构决策记录，写明决定、理由、放弃的方案和代价 |
| 张量并行 | 把一个模型拆到多张显卡上计算 |
| 在线 FP8 | 推理加载时把权重转为 8 位浮点，显存和计算量减半 |
| LoRA 合并 | 把微调得到的少量新增参数加回原模型，得到完整权重 |
| 贪心解码 | 每一步选概率最高的词，结果确定 |
| MBR 解码 | 生成多个候选，选与其他候选平均最相似的一个 |
| 重复循环 | 模型反复生成同一内容直到长度上限 |
| 留出集 | 官方验证集中不参与训练的 300 段对话 |
| 配对 bootstrap | 对同一批样本上两个模型的差异重采样，估计差异的可信区间 |
| 消融实验 | 每次只改变一个因素，观察其单独贡献 |
| 责任链 / 策略 / 空对象模式 | 依次交给一串处理者 / 可互换的做法由配置选择 / 用“不做事”的实现代替条件判断 |

# 附录 B　v1 推理配置 {.unnumbered}

`participant/configs/inference_config.json`（官方字段名不变，decoding 为新增）：

```json
{
  "backend": "openai_compatible",
  "model_path": "./model",
  "base_url": "http://127.0.0.1:8000/v1",
  "api_model": "model",
  "request_timeout_seconds": 600,
  "api_options": {
    "chat_template_kwargs": {"enable_thinking": false},
    "stop": ["\"memory_refs\":[]}"],
    "include_stop_str_in_output": true
  },
  "generation": {"max_new_tokens": 768, "do_sample": false},
  "decoding": {"mode": "greedy", "loop_guard": true, "loop_check_every": 8,
               "n": 6, "temperature": 0.7, "top_p": 0.95, "seed": 1},
  "performance_rounds": 100,
  "hardware_label": "2x NVIDIA RTX 4090 24GB (official eval)"
}
```

decoding.mode 改为 fieldwise_mbr 时开启字段级 MBR；增加 decoding.profile_taus 时开启画像校准。DR-10 整改后超时改为 60。

# 附录 C　课程知识点与本文档落点 {.unnumbered}

| 讲次 | 知识点 | 落点 |
|------|--------|------|
| 第 6 讲 | 设计的四类工作与五类设计元素 | 第 3～8 章 |
| 第 6 讲 | 显式需求与隐式需求 | 2.2 节 |
| 第 6 讲 | 模块化、信息隐藏、功能独立、重构 | 3.7、4.1、4.4 节 |
| 第 6 讲 | 部署设计元素 | 3.6 节 |
| 第 7 讲 | 架构决策记录 | 第 6 章 |
| 第 7 讲 | 六种体系结构风格及组合 | 3.1、3.2 节 |
| 第 7 讲 | 语境图、原型、构件细化、行走骨架 | 1.4、3.4、3.5 节 |
| 第 7 讲 | 权衡分析、基于模式的评审 | 9.1、9.2 节 |
| 第 7 讲 | 构件设计原则与打包原则、内聚与耦合 | 3.7、4.4、9.3 节 |
| 第 7 讲 | 构件级设计步骤 | 第 7 章 |
| 第 7 讲 | 基于构件的软件工程，检查智能体引入的依赖 | 9.3 节 |
| 第 8 讲 | 用户体验要素、黄金法则、心智模型 | 第 8 章 |
| 第 8 讲 | 设计模式（责任链、策略、适配器、空对象） | C-03、M06、M05、ADR-12 |

# 附录 D　参考资料 {.unnumbered}

1. Roger S. Pressman, Bruce R. Maxim. *Software Engineering: A Practitioner's Approach*, 9th ed. McGraw-Hill.
2. 南开大学软件学院《软件工程》课件第 5～8 讲，2026 年秋季学期。
3. ISO/IEC/IEEE 42010:2011 *Systems and software engineering — Architecture description*.
4. 咕咕嘎嘎.《灵犀伴语：项目立项与需求规格说明书（交付物一）》V1.0，2026-10-18。
5. 咕咕嘎嘎.《数字人综合情感陪伴对话模型：赛题分析、隐藏问题与方案设计》v0.9（实验报告），2026-10-16。
6. 赛事官方资料包：README.md、start.sh、run_inference.py、submission_schema.json、平台实例创建说明。
7. Kwon W. et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.
8. Hu E. et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
9. Suzgun M. et al. *Follow the Wisdom of the Crowd: Effective Text Generation via Minimum Bayes Risk Decoding*. Findings of ACL 2023.
