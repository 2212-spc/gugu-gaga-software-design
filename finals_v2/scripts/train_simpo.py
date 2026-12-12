"""Response-span SimPO + full-chosen SFT-anchor DDP trainer for 2x RTX 4090."""
import argparse, json, math, os, random
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--beta", type=float, default=2.5)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--sft_weight", type=float, default=0.35)
p.add_argument("--lr", type=float, default=1.8e-5)
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--grad_accum", type=int, default=8)
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--lora_r", type=int, default=32)
p.add_argument("--lora_alpha", type=int, default=64)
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
rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
if rank == 0:
    print(f"SimPO rows={len(rows)}, beta={args.beta}, gamma={args.gamma}, sft_w={args.sft_weight}, lr={args.lr}, ep={args.epochs}", flush=True)

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lcfg = LoraConfig(
    r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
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

n_per_rank = len(rows) // world
steps_per_epoch = max(1, n_per_rank // args.grad_accum)
total_steps = max(1, int(round(steps_per_epoch * args.epochs)))
warm = max(1, int(0.08 * total_steps))

def lr_at(s):
    if s < warm:
        return args.lr * (s + 1) / warm
    pr = (s - warm) / max(1, total_steps - warm)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))

def encode_comp(text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"] + [IM_END]
    marker = '"response_text":'
    s_char = text.index(marker) + len(marker) if marker in text else 0
    rmask = [1.0 if (a < len(text) and b > s_char) else 0.0 for (a, b) in enc["offset_mapping"]] + [1.0]
    return ids, rmask

def comp_logps(pids, cids, rmask):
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
    tok_lp = torch.gather(logps, -1, y.unsqueeze(-1)).squeeze(-1)  # [1, K]
    full_avg_lp = tok_lp.mean()
    resp_avg_lp = (tok_lp * m).sum() / m.sum().clamp_min(1.0)
    return resp_avg_lp, full_avg_lp

step = 0
ep = 0
done = False
ddp.train()
acc_simpo = acc_sft = acc_margin = acc_pos = acc_cnt = 0.0

while not done:
    rng_ep = random.Random(42 + ep)
    order = list(range(len(rows)))
    rng_ep.shuffle(order)
    mine = order[rank::world][:n_per_rank]
    for i in range(0, steps_per_epoch * args.grad_accum, args.grad_accum):
        if step >= total_steps:
            done = True
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        for j in range(args.grad_accum):
            r = rows[mine[i + j]]
            pids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            cids, cmask = encode_comp(r["chosen"])
            rids, rmask = encode_comp(r["rejected"])
            ctx = ddp.no_sync() if j < args.grad_accum - 1 else torch.enable_grad()
            with ctx:
                lp_c_resp, lp_c_full = comp_logps(pids, cids, cmask)
                lp_r_resp, _ = comp_logps(pids, rids, rmask)
                margin = lp_c_resp - lp_r_resp
                simpo_loss = -F.logsigmoid(args.beta * margin - args.gamma)
                sft_nll = -lp_c_full
                loss = (simpo_loss + args.sft_weight * sft_nll) / args.grad_accum
                loss.backward()
            acc_simpo += float(simpo_loss.item())
            acc_sft += float(sft_nll.item())
            acc_margin += float(margin.item())
            acc_pos += 1.0 if float(margin.item()) > 0 else 0.0
            acc_cnt += 1.0
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == total_steps:
            st = torch.tensor([acc_simpo, acc_sft, acc_margin, acc_pos, acc_cnt], device=dev, dtype=torch.float64)
            dist.all_reduce(st)
            if rank == 0:
                cnt = max(1.0, st[4].item())
                print(
                    f"step {step}/{total_steps} lr {lr_at(step):.2e} gn {gn:.3f} "
                    f"simpo {st[0].item()/cnt:.4f} sft {st[1].item()/cnt:.4f} "
                    f"margin {st[2].item()/cnt:+.4f} acc {st[3].item()/cnt:.3f}",
                    flush=True,
                )
            acc_simpo = acc_sft = acc_margin = acc_pos = acc_cnt = 0.0
    ep += 1
    if step >= total_steps:
        done = True

if rank == 0:
    model.save_pretrained(args.out)
    print("SimPO saved ->", args.out, flush=True)
dist.barrier()
dist.destroy_process_group()
