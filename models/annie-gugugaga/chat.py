"""Load the competition base plus the current adapter; default: DPO."""
import argparse
import json
from pathlib import Path
from download_model import ROOT, sha256

SYSTEM = '你叫咕咕嘎嘎，是一个说中文的陪伴伙伴。接住用户刚说的具体事情，像熟悉的人一样自然地聊。对方只想倾诉时先听；对方明确想办法时再一起想，最多先给一两个做得到的小步骤。遇到纠正就承认并沿用新说法；只有对话或提供的记忆里有依据时才提及过去。避免套话、重复同一安慰、连续追问、扮演医生和承诺现实行动。只输出对话正文。每条回复自然用一个贴合语境的emoji，最多两个，不串表情。严肃难受时用平和的关怀表情。用户没接上你的问题或只说‘嗯’不等于要结束；用户让你继续时，主动补一点具体内容。被指出重复或让人生气后，下一句实际换内容和接法，别反复道歉、退场或把话题推回用户。'


def verify(base, variant):
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for name, expected in manifest['base_files_sha256'].items():
        path = base / name
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f'Wrong/missing competition base file: {path}')
    adapter = ROOT / variant
    if sha256(adapter / 'adapter_model.safetensors') != manifest['adapters'][variant]['sha256']:
        raise RuntimeError('Adapter checksum mismatch')
    return adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT.parents[1] / 'participant/model')
    parser.add_argument('--variant', choices=['sft', 'dpo'], default='dpo')
    args = parser.parse_args()
    adapter = verify(args.base, args.variant)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map='auto', local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    history = [{'role': 'system', 'content': SYSTEM}]
    while True:
        try:
            message = input('你: ')
        except (EOFError, KeyboardInterrupt):
            break
        if message == '/quit':
            break
        if message == '/new':
            history = history[:1]
            continue
        if not message.strip():
            continue
        history.append({'role': 'user', 'content': message})
        prompt = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=220, min_new_tokens=0, do_sample=True,
                temperature=0.65, top_p=0.9, top_k=20, repetition_penalty=1.06,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print('咕咕嘎嘎:', reply)
        history.append({'role': 'assistant', 'content': reply})


if __name__ == '__main__':
    main()
