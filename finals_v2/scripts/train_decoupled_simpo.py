"""Decoupled alternating trainer: 50% field-weighted v1 anchors + 50% response-span SimPO contrast pairs."""
import argparse, json, math, os, random, sys
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, "/mnt/storage/project/code")
from common import EMOTIONS, build_messages, target_obj, target_text, random_test_id

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--anchors", required=True)
p.add_argument("--pairs", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=90)
p.add_argument("--grad_accum", type=int, default=8)
p.add_argument("--lr", type=float, default=1.6e-5)
p.add_argument("--beta", type=float, default=2.5)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--sft_resp_w", type=float, default=0.20)
p.add_argument("--max_len", type=int, default=2048)
args = p.parse_args()

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local)
dev = torch.device("cuda", local)
torch.manual_seed(42 + rank)
os.makedirs(args.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
anchors = [json.loads(l) for l in open(args.anchors, encoding="utf-8")]
pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8")]
if rank == 0:
    print(f"Decoupled SimPO: anchors={len(anchors)}, pairs={len(pairs)}, steps={args.steps}, lr={args.lr}", flush=True)

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lcfg = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lcfg)
for _, prm in model.named_parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()
if rank == 0:
    model.print_trainable_parameters()

ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False)
params = [prm for prm in model.parameters() if prm.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999))

total_steps = args.steps
warm = max(1, int(0.08 * total_steps))
def lr_at(s):
    if s < warm:
        return args.lr * (s + 1) / warm
    pr = (s - warm) / max(1, total_steps - warm)
    return args.lr * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * pr)))

W = {"resp": 1.0, "emo": 3.0, "prof": 2.0, "other": 0.5}

def encode_anchor(r, rng):
    emo_order = rng.sample(EMOTIONS, len(EMOTIONS))
    sid = random_test_id(rng, r["turn"])
    obj = target_obj(r["emotion"], r["profile"], r["response"], "labels_first")
    ttext = target_text(obj)
    enc = tok(ttext, add_special_tokens=False, return_offsets_mapping=True)
    tids = enc["input_ids"] + [IM_END]
    spans = []
    for field, cat in (("emotion_label", "emo"), ("user_profile", "prof"), ("response_text", "resp")):
        marker = json.dumps(field) + ":"
        s = ttext.index(marker) + len(marker)
        v = json.dumps(obj[field], ensure_ascii=False, separators=(",", ":"))
        spans.append((s, s + len(v), cat))
    wts = []
    for (a, b) in enc["offset_mapping"]:
        cat = "other"
        for s, e, c in spans:
            if a < e and b > s:
                cat = c
                break
        wts.append(W[cat])
    wts.append(W["other"])
    hist = r["history"]
    while True:
        msgs = build_messages(sid, hist, emo_order)
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        if len(pids) + len(tids) <= args.max_len or len(hist) <= 1:
            break
        hist = hist[2:]
    ids = (pids + tids)[:args.max_len]
    labels = ([-100] * len(pids) + tids)[:args.max_len]
    weights = ([0.0] * len(pids) + wts)[:args.max_len]
    return ids, labels, weights

def encode_comp(text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"] + [IM_END]
    marker = '"response_text":'
    s_char = text.index(marker) + len(marker) if marker in text else 0
    rmask = [1.0 if (a < len(text) and b > s_char) else 0.0 for (a, b) in enc["offset_mapping"]] + [1.0]
    return ids, rmask

def comp_resp_logp(pids, cids, rmask):
    max_p = args.max_len - len(cids)
    if max_p < 64:
        pids = pids[-max(64, args.max_len - len(cids)):]
    ids = (pids + cids)[:args.max_len]
    K = min(len(cids), len(ids) - 1)
    x = torch.tensor([ids], device=dev)
    y = torch.tensor([ids[-K:]], device=dev)
    m = torch.tensor([rmask[-K:]], device=dev, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = ddp(input_ids=x, logits_to_keep=K + 1).logits[:, :-1, :].float()
    logps = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(logps, -1, y.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * m).sum() / m.sum().clamp_min(1.0)

rng_anc = random.Random(101 + rank)
rng_pair = random.Random(202 + rank)
anc_order = list(range(len(anchors))); rng_anc.shuffle(anc_order)
pair_order = list(range(len(pairs))); rng_pair.shuffle(pair_order)
anc_ptr = pair_ptr = 0

ddp.train()
acc_anc = acc_sim = acc_mar = acc_pos = cnt_anc = cnt_sim = 0.0

for step in range(1, total_steps + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step - 1)
    for j in range(args.grad_accum):
        ctx = ddp.no_sync() if j < args.grad_accum - 1 else torch.enable_grad()
        if j % 2 == 0:
            # Anchor SFT micro-step
            if anc_ptr >= len(anc_order):
                rng_anc.shuffle(anc_order); anc_ptr = 0
            r = anchors[anc_order[anc_ptr]]; anc_ptr += 1
            ids, labels, wts = encode_anchor(r, rng_anc)
            K = sum(1 for v in labels if v != -100) + 1
            x = torch.tensor([ids], device=dev)
            y = torch.tensor([(labels[1:] + [-100])[-K:]], device=dev)
            w = torch.tensor([(wts[1:] + [0.0])[-K:]], device=dev)
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(input_ids=x, logits_to_keep=K).logits.float()
                nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="none")
                loss_anc = (nll * w.view(-1)).sum() / w.sum().clamp_min(1e-6)
                (loss_anc / args.grad_accum).backward()
            acc_anc += float(loss_anc.item())
            cnt_anc += 1.0
        else:
            # SimPO contrast micro-step
            if pair_ptr >= len(pair_order):
                rng_pair.shuffle(pair_order); pair_ptr = 0
            r = pairs[pair_order[pair_ptr]]; pair_ptr += 1
            pids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            cids, cmask = encode_comp(r["chosen"])
            rids, rmask = encode_comp(r["rejected"])
            with ctx:
                lp_c = comp_resp_logp(pids, cids, cmask)
                lp_r = comp_resp_logp(pids, rids, rmask)
                margin = lp_c - lp_r
                simpo_loss = -F.logsigmoid(args.beta * margin - args.gamma)
                loss_sim = simpo_loss - args.sft_resp_w * lp_c
                (loss_sim / args.grad_accum).backward()
            acc_sim += float(simpo_loss.item())
            acc_mar += float(margin.item())
            acc_pos += 1.0 if float(margin.item()) > 0 else 0.0
            cnt_sim += 1.0

    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step % 10 == 0 or step == total_steps:
        st = torch.tensor([acc_anc, cnt_anc, acc_sim, acc_mar, acc_pos, cnt_sim], device=dev, dtype=torch.float64)
        dist.all_reduce(st)
        if rank == 0:
            ca = max(1.0, st[1].item()); cs = max(1.0, st[5].item())
            print(
                f"step {step}/{total_steps} lr {lr_at(step-1):.2e} gn {gn:.3f} "
                f"anc_nll {st[0].item()/ca:.4f} simpo {st[2].item()/cs:.4f} "
                f"margin {st[3].item()/cs:+.4f} acc {st[4].item()/cs:.3f}",
                flush=True,
            )
        acc_anc = acc_sim = acc_mar = acc_pos = cnt_anc = cnt_sim = 0.0

if rank == 0:
    model.save_pretrained(args.out)
    print("Decoupled SimPO saved ->", args.out, flush=True)
dist.barrier()
dist.destroy_process_group()
