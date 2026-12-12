# `model_v2_final` 模型权重下载与无损还原指南

- **对应 Release**：[`model-v2-final`](https://github.com/2212-spc/gugu-gaga-software-design/releases/tag/model-v2-final)（Pre-release，不影响初赛 `model-v1` 与 `main` 分支）
- **模型规格**：Qwen3-8B BF16（共 5 个 `.safetensors` 分片，`16,381,516,776` 字节），由初赛合并权重 `model-v1` 经 **50% `v1` 锚点 SFT + 50% 响应区间解耦 SimPO**（`simpo_r2`, 90 steps）微调合并得到。
- **本目录保存内容**：`config.json`、`generation_config.json`、`model.safetensors.index.json`、`MODEL_MANIFEST.json`、`MODEL_PARTS.json`、`MODEL_SHA256SUMS`、`MODEL_PARTS_SHA256SUMS`、`simpo_r2_lora.tar.gz.sha256`。

---

## 方式一：拉取 9 个 2GB 切片并还原完整模型（16.38 GB）

1. 将本仓库 `participant/model/` 中的 tokenizer 文件（`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`）与本目录的 `config.json`、`generation_config.json`、`model.safetensors.index.json` 放入目标目录 `./model_v2_final/`；
2. 下载 Release `model-v2-final` 中的全部 9 个 `.part*` 文件及 `MODEL_PARTS_SHA256SUMS`、`MODEL_SHA256SUMS` 到 `./model_v2_final/`（境内可使用 `gh` CLI 或高速镜像代理）；
3. 校验切片完整性并合并还原：

```bash
cd ./model_v2_final
sha256sum -c MODEL_PARTS_SHA256SUMS

for i in 1 2 3 4; do
  cat model-0000${i}-of-00005.safetensors.part* > model-0000${i}-of-00005.safetensors
done
mv model-00005-of-00005.safetensors.part001 model-00005-of-00005.safetensors

sha256sum -c MODEL_SHA256SUMS
rm -f *.part*
```

---

## 方式二：基于初赛 `model-v1` 轻量合并还原（仅需下载 308 MB）

若本地已还原初赛 `model-v1`，只需从 Release `model-v2-final` 下载 `simpo_r2_lora.tar.gz` 与 `simpo_r2_lora.tar.gz.sha256`：

```bash
sha256sum -c simpo_r2_lora.tar.gz.sha256
tar -xzf simpo_r2_lora.tar.gz

python finals_v2/scripts/merge_lora_safe.py \
  --base /path/to/model_v1 \
  --lora ./simpo_r2 \
  --out ./model_v2_final
```
