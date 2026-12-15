#!/usr/bin/env bash
# Online preparation only. Startup never invokes this script.
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
for utility in sha256sum curl; do command -v "$utility" >/dev/null; done
: "${HF_ENDPOINT:=https://huggingface.co}"
: "${TTS_SOURCE:=$HF_ENDPOINT/Qwen/Qwen3-TTS-12Hz-1.7B-Base/resolve/main}"
: "${ASR_SOURCE:=$HF_ENDPOINT/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main}"
: "${V1_SOURCE:=https://github.com/2212-spc/gugu-gaga-software-design/releases/download/model-v1}"
metadata="$PWD/../participant/model"

# Resume interrupted downloads and publish only verified files.
verify_digest() {
    [[ -f "$2" ]] && printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}
fetch_asset() {
    local digest="$1" target="$2" url="$3"
    if verify_digest "$digest" "$target"; then return; fi
    if [[ -e "$target" || -L "$target" ]]; then
        echo "保留现有文件，校验不符，请另选空目录：$target" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$target")"
    if ! verify_digest "$digest" "$target.part"; then
        curl --fail --location --proto '=https' --retry 3 --connect-timeout 15 \
            --continue-at - --output "$target.part" "$url"
    fi
    if ! verify_digest "$digest" "$target.part"; then
        echo "下载校验失败，检查来源并移走损坏的临时文件：$target.part" >&2
        exit 1
    fi
    mv -- "$target.part" "$target"
}
download_voice_assets() {
    local manifest="$1" folder="$2" url="$3" digest name
    while read -r digest name; do
        fetch_asset "$digest" "$folder/$name" "$url/$name"
    done < "manifests/$manifest.sha256"
    echo "$manifest 校验通过"
}
download_chat_model() {
    local digest name part_hash part
    local -a chunks
    mkdir -p "$LLM_DIR"
    while read -r digest name; do
        if verify_digest "$digest" "$LLM_DIR/$name"; then continue; fi
        if [[ -e "$LLM_DIR/$name" || -L "$LLM_DIR/$name" ]]; then
            echo "目标文件与 model-v1 不同，未覆盖：$LLM_DIR/$name" >&2
            exit 1
        fi
        if [[ "$name" == *.safetensors ]]; then
            chunks=()
            while read -r part_hash part; do
                if [[ "$part" == "$name".part* ]]; then
                    fetch_asset "$part_hash" "$LLM_DIR/parts/$part" "$V1_SOURCE/$part"
                    chunks+=("$LLM_DIR/parts/$part")
                fi
            done < "$metadata/MODEL_PARTS_SHA256SUMS"
            (( ${#chunks[@]} > 0 )) || exit 1
            cat "${chunks[@]}" > "$LLM_DIR/$name.part"
        else
            cp -- "$metadata/$name" "$LLM_DIR/$name.part"
        fi
        verify_digest "$digest" "$LLM_DIR/$name.part" || { echo "文件校验失败：$name" >&2; exit 1; }
        mv -- "$LLM_DIR/$name.part" "$LLM_DIR/$name"
    done < "$metadata/MODEL_SHA256SUMS"
    echo 'model-v1 校验通过'
}
case "${1:-all}" in
    all|voice)
        download_voice_assets asr "$ASR_DIR" "$ASR_SOURCE"
        download_voice_assets tts "$TTS_DIR" "$TTS_SOURCE"
        if [[ "${1:-all}" == all && "$LLM_MODE" == managed ]]; then download_chat_model; fi
        ;;
    llm) download_chat_model ;;
    *) echo '用法：bash download-models.sh [all|voice|llm]' >&2; exit 2 ;;
esac
