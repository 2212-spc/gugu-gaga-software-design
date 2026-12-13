# 咕咕嘎嘎 · 数字人情感陪伴

本仓库收录软件设计说明书、服务器上的训练与推理源码、实验记录，以及提交模型的下载入口。

| 内容 | 位置 |
|---|---|
| 软件设计说明书 | [PDF](交付物二_软件设计说明书.pdf) / [Word](交付物二_软件设计说明书.docx) |
| 训练代码、方案和实验记录 | [专家评审材料](AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎/README.md) |
| 推理入口、配置、分词器和自检数据 | [participant/](participant/) |
| 设计文档源文件与脚本 | [附件_源文件与脚本/](附件_源文件与脚本/) |
| 合并模型权重（约 16.4 GB） | [model-v1 Release](https://github.com/2212-spc/gugu-gaga-software-design/releases/tag/model-v1) |

## annie-gugugaga 当前模型

本分支归档第 3 轮 SFT 与 DPO LoRA，默认使用 DPO。底座为原初赛合并模型。下载、校验和加载步骤见 [当前模型说明](models/annie-gugugaga/README.md)。这是试验版本，未完成全部质量验收。

## 下载并还原初赛底座权重

权重来自服务器的 `participant/model/`，为 Qwen3-8B + LoRA 合并后的 BF16 模型。为满足 GitHub Release 单附件大小限制，每个权重文件拆成不超过 2,000,000,000 字节的分片。配置、分词器和模型许可证已保存在仓库中。

在仓库根目录运行（需要 GitHub CLI）：

```bash
gh release download model-v1 --repo 2212-spc/gugu-gaga-software-design --pattern '*.part*' --dir participant/model
cd participant/model
sha256sum -c MODEL_PARTS_SHA256SUMS
for index in 00001 00002 00003 00004 00005; do
    name="model-${index}-of-00005.safetensors"
    cat "${name}".part* > "${name}"
done
sha256sum -c MODEL_SHA256SUMS
```

校验成功后可删除 `.part*` 下载分片以释放磁盘空间。macOS 可用 `shasum -a 256 -c MODEL_SHA256SUMS` 校验。下载和还原期间建议预留至少 35 GB 空间。

## 推理与训练

推理环境和平台设置见[部署与提交指南](AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎/部署与提交指南.md)，训练过程见[复现说明](AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎/复现说明.md)。原始材料中的训练机绝对路径需按实际环境调整。

```bash
bash participant/start.sh test_inference_data.jsonl result
```

原 model-v1 归档包含初赛合并权重、自检数据和实验记录。当前第 3 轮独立 LoRA 适配器与加载说明见上方 annie-gugugaga 入口；完整训练集不随本分支发布。
