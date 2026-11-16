# 5　接口约定

## 5.1　通用约定

| 方面 | 约定 |
|------|------|
| 编码与格式 | UTF-8；JSONL 每行一个对象，紧凑分隔符，与官方脚本一致 |
| 标签取值 | 模块间传递英文枚举值，中文名只在演示端显示 |
| 枚举来源 | 从官方 submission_schema.json 加载，按文件中的顺序渲染 |
| 错误分级 | E0 致命错误（参数错误、测试文件损坏、模型服务未就绪）以非 0 返回码退出；E1 单条错误（生成失败、超时、解析失败）写失败值后继续；E2 警告只记日志 |
| 日志 | 写到标准错误，只记样本编号、长度、耗时和错误类型，不记对话原文（NFR-08） |
| 配置 | 官方字段名不变，新增参数放在配置文件的 decoding 等新增对象下，阈值和词表不写在代码里 |
| 版本 | 代码用 Git 标签标识，权重、数据切分、配置用 SHA-256 登记 |
| 变更 | IF-E1～IF-E4 的任何改动按需求变更处理；内部接口改动须通知调用方负责人 |

## 5.2　外部接口

### IF-E1　评测命令行（主办方调用 M01）

| 项 | 约定 |
|----|------|
| 调用 | `bash /root/participant/start.sh TEST_FILE RESULT_DIR` |
| 返回码 | 0 成功；1 输入或环境错误，或过半样本无法解析；2 参数个数错误；130、143 被中断 |
| 前置条件 | conda_env 存在，权重位于 participant/model，hardware_label 已填写 |
| 后置条件 | RESULT_DIR 中只有两个结果文件被覆盖，vLLM 进程已关闭 |
| 追溯 | FR-01、FR-02、FR-04、CON-01、CON-02、CON-05、CON-07、CON-09 |

### IF-E2　测试输入（主办方提供给 M03）

字段为 id、conversation_id、target_user_turn_id、history，含义见交付物一 7.2 节。M03 检查 id 非空且不重复、history 至少一轮且末轮为 user，不满足时报行号并以返回码 1 退出；target_user_turn_id 与末轮编号不一致时只记警告。追溯：FR-02、FR-03。

### IF-E3　预测结果（M10 写给主办方）

| 字段 | 合法取值 | 失败值 |
|------|----------|--------|
| id | 与输入逐字符相同 | 不允许失败 |
| response_text | 非空中文，不含思考标签、代码围栏、JSON 片段 | 兜底回复（见 C-03） |
| emotion_label | 16 个枚举值之一 | 空字符串 |
| user_profile | 三个数组，各为对应枚举的不重复子集 | 对应数组为空 |
| memory_refs | mem_ 加 6 位数字的数组 | 空数组 |

官方 schema 要求 id 形如 test_000001_t5，官方样例却是 test1_000001_t5。按 FR-03 一律原样复制，校验时跳过 id 格式检查。追溯：FR-03、FR-05、FR-40、CON-06。

### IF-E4　性能报告（M11 写给主办方）

键名与官方脚本完全一致，不增不减。截断次数、守卫触发次数等内部统计只写到日志，因为 CON-07 不允许在结果目录写其他文件。v1 在报告中多写了 request_failure_count，记为 DR-08。追溯：FR-50、FR-51、CON-07、CON-08。

### IF-E5　模型服务（M05 调用 vLLM）

| 操作 | 调用与参数 |
|------|------------|
| 启动 | `vllm serve 模型目录 --tensor-parallel-size 2 --quantization fp8 --max-model-len 32768 --enable-prefix-caching --generation-config vllm`，只监听 127.0.0.1；双卡启动失败时以单卡、16K 重启一次 |
| 健康检查 | `GET /health`，每秒一次，最多 900 次 |
| 生成 | `POST /v1/chat/completions`，stream=true，贪心，max_tokens 768，关闭思考模式，停止串为 `"memory_refs":[]}` |
| 打分 | 同一接口带 logprobs，仅在画像校准开启时使用（默认关闭） |

请求失败时重试一次，仍失败返回空文本，由 C-03 兜底。设计规定单条超时 60 s（FR-06）；v1 沿用官方的 600 s，记为 DR-10。追溯：FR-06、FR-10、NFR-01、NFR-02。

### IF-E6　演示端 HTTP 接口（M31 调用 M30）

| 方法与路径 | 请求 | 响应 | 错误 |
|------------|------|------|------|
| POST /api/session | 无 | session_id | — |
| POST /api/chat | session_id、message（1～2000 字） | 回复、情绪及中文名、画像及中文名、风险等级 | 400 输入不合法；404 会话不存在；503 模型不可用 |
| DELETE /api/session/{id} | 无 | ok | 404 |
| GET /api/health | 无 | model_ready | — |

会话只存在进程内存中，30 分钟无活动自动删除，只监听局域网。追溯：FR-90、FR-91、NFR-08、NFR-12。

### IF-E7　技术资料包（M25 提供给技术专家评审）

位于镜像 /root 下，按 CON-12 命名，包含技术方案、实验设计与报告、训练日志与调优过程、实验台账、复现说明和第三方许可证清单。追溯：FR-81、NFR-13。

## 5.3　内部接口

内部接口以 Python 协议定义。模型网关拆为生成和打分两个接口，演示端只依赖生成接口；M12 只依赖这些抽象接口，具体实现在启动时按配置装配。

```python
class ContextBuilder(Protocol):          # IF-I3，M04
    def build(self, sample: Sample) -> PromptBundle: ...
class Generator(Protocol):               # IF-I4a，M05
    def generate(self, messages: list[Message], params: GenParams) -> Generation: ...
class Scorer(Protocol):                  # IF-I4b，M05
    def score(self, prefix: str, candidates: list[str]) -> list[float]: ...
class LabelPostProcessor(Protocol):      # IF-I5，M06
    def decide(self, ctx: SampleContext) -> LabelDecision: ...
class RepairHandler(Protocol):           # IF-I6，M07
    def handle(self, ctx: SampleContext) -> SampleContext: ...
class SafetyGuard(Protocol):             # IF-I7，M08
    def review(self, ctx: SampleContext) -> SafetyVerdict: ...
class MemoryRetriever(Protocol):         # IF-I8，M09
    def retrieve(self, sample: Sample) -> list[str]: ...
```

| 编号 | 接口 | 提供方 | 后置条件 | 出错时 |
|------|------|--------|----------|--------|
| IF-I1 | load_config(path) | M02 | 返回只读配置，正式运行时 hardware_label 不是占位值 | ConfigError，E0 |
| IF-I2 | read_samples(path) | M03 | 顺序与文件一致 | InputError（含行号），E0 |
| IF-I3 | build(sample) | M04 | 提示长度不超过预算，偏好语句保留 | 不抛异常 |
| IF-I4a | generate(messages, params) | M05 | 返回文本、结束原因、token 数、耗时 | GenerationError，E1 |
| IF-I4b | score(prefix, candidates) | M05 | 返回与候选等长的对数概率 | GenerationError，回退主策略 |
| IF-I5 | decide(ctx) | M06 | 情绪与画像均为合法取值 | 不抛异常 |
| IF-I6 | handle(ctx) | M07 | 链末端的预测必定通过 schema 校验 | 不抛异常 |
| IF-I7 | review(ctx) | M08 | 返回风险等级，回复仍非空 | 不抛异常，自身故障按 L2 处理 |
| IF-I8 | retrieve(sample) | M09 | 返回去重的合法编号，当前为空 | 不抛异常 |
| IF-I9 | append(pred)、record(id, ms)、finalize() | M10、M11 | 每行写出后已落盘 | IOError，E0 |
| IF-I10 | build(split_cfg) | M20 | 同一配置两次结果相同 | DataError |
| IF-I11 | evaluate(pred, gold)、compare(a, b) | M22 | 输出 FR-72 规定的全部指标 | EvalError |
| IF-I12 | append(record)、get(exp_id) | M23 | 只追加不修改 | LedgerError |
| IF-I13 | run(tag) | M24 | 12 项逐项给出结果，全部通过才放行 | 无法执行的项记为不通过 |

## 5.4　数据设计

| 对象 | 主要属性 | 追溯 |
|------|----------|------|
| Sample | id、conversation_id、target_turn、history（轮次编号、角色、内容） | FR-02 |
| PromptBundle | messages、保留的轮次、偏好所在轮次、是否截断、token 数 | FR-07、FR-12 |
| Generation | 文本、结束原因、输入与输出 token 数、耗时 | FR-10 |
| SampleContext | 样本、提示、生成结果、草稿、预测、标记集合、耗时 | 3.3 节 |
| Prediction | 与 IF-E3 的五个字段一一对应 | FR-05 |
| SafetyVerdict | 风险等级 0～3、风险类别、改写后的回复 | FR-60～FR-62 |
| LedgerRecord | 实验编号、类型、目的、代码标签、数据与配置及权重的哈希、参数、指标、卡时、节点、负责人、结论、时间 | FR-73 |
| GateReport | 版本标签、12 项结果及证据、是否通过、批准人 | FR-82 |

持久化数据：

| 数据 | 位置 | 写入方 | 说明 |
|------|------|--------|------|
| 推理配置 | participant/configs/ | 人工 | 进 Git，提交前由门禁检查 |
| 枚举、提示模板、安全词表 | lingxi/core/resources/ | 人工 | 进 Git；安全词表修改须两人评审 |
| 结果文件 | RESULT_DIR | M10、M11 | 每次运行覆盖 |
| 数据切分清单 | data/proc/ | M20 | 切分后不再改动 |
| 训练配置、日志、评测结果 | cfg/、runs/、evals/ | M21、M22 | 原样放入技术资料包 |
| 适配器与合并权重 | 训练节点 runs/、final/ | M21 | 不进 Git，哈希写入 v1_model.sha256 |
| 实验台账、门禁报告 | docs/ | M23、M24 | 只追加 |
| 平台自检集 | selfcheck/ | M22 | 留出集前 100 条，随镜像提交 |
| 演示会话 | 进程内存 | M30 | 不落盘 |

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

```{=latex}
\newpage
```
