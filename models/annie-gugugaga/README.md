# annie-gugugaga · 第 3 轮模型

当前模型是初赛合并权重上的 LoRA，训练运行名 `public-multiturn-r03-human-anchors`。默认加载 **DPO**，同时保留其 SFT 检查点。两份适配器各 174,655,536 字节，原样保存，未重新量化或转换。

底座使用本仓库 `model-v1` Release 中的**初赛合并模型**；不能替换为官方 Qwen3-8B。服务器上的五个底座权重分片已与仓库原有 SHA256 清单逐一核对。`manifest.json` 保存底座及适配器校验值。

这是获准上线试聊的试验版本，尚未完成全部质量验收，不宣称优于千问。已观察到少量重复循环、比喻承接和 emoji 遗漏问题。

## 下载与运行

先按仓库根 README 还原 `participant/model` 初赛底座。大文件沿用仓库既有的 GitHub Releases 存储方式；当前适配器存于 `annie-gugugaga-r03` Release，分支保留配置、校验清单和加载代码。

在仓库根目录运行：

```bash
python3 models/annie-gugugaga/download_model.py --variant all
python3 -m pip install -r models/annie-gugugaga/requirements.txt
python3 models/annie-gugugaga/chat.py
# 对照 SFT：
python3 models/annie-gugugaga/chat.py --variant sft
```

加载前会校验全部底座权重及所选适配器，缺失或不匹配会停止。默认 BF16 加载，建议使用具备足够显存的 CUDA GPU。`/new` 清空对话，`/quit` 退出。切换版本时重新启动，避免沿用另一模型的历史。

提示词和采样参数随加载脚本保存：不思考模式、最高 220 个新 token、最低 0、temperature 0.65、top_p 0.9、top_k 20、repetition_penalty 1.06。没有强制最低长度、自动补问或生成后拼接 emoji。

该入口只复现模型对话，不包含线上应用的长期记忆、安全弹窗及紧急呼叫按钮。原 `participant/start.sh` 仍加载初赛底座；请使用上面的新入口加载当前 DPO。

## 训练来源

从初赛底座开始进行 SFT，再在 SFT 上进行 DPO；SFT 195 步，DPO 20 步，LoRA rank 16、alpha 32。训练保留人工选择/亲写目标，加入筛选的多轮对话和纠错样本。初赛 100 条自检仅用于回归。原始人工标注、私聊、教师 API 凭据均不包含在发布包中。底座许可证见 `participant/model/LICENSE`。
