"""LoRA SFT for the emotion-companion JSON task (torchrun, DDP, bs=1/GPU, no padding).

usage: torchrun --nproc_per_node N train.py --config cfg.json
"""
import argparse, json, math, os, random, sys, time
import torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMOTIONS, build_messages, target_obj, target_text, random_test_id

p = argparse.ArgumentParser(); p.add_argument("--config", required=True)
args = p.parse_args()
cfg = json.load(open(args.config))
C = lambda k, d=None: cfg.get(k, d)

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ.get("LOCAL_RANK", 0)); torch.cuda.set_device(local)
dev = torch.device("cuda", local)
torch.manual_seed(C("seed", 42) + rank); random.seed(C("seed", 42) + rank)
out_dir = C("out_dir"); os.makedirs(out_dir, exist_ok=True)
def log(*a):
    if rank == 0:
        s = " ".join(str(x) for x in a); print(s, flush=True)
        open(os.path.join(out_dir, "train_log.txt"), "a").write(s + "\n")
if rank == 0: json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
tok = AutoTokenizer.from_pretrained(C("model_path"))
IM_END = tok.convert_tokens_to_ids("<|im_end|>")

# ---------------- data ----------------
rows = []
for path, mult in C("data"):
    rs = [json.loads(l) for l in open(path)]
    if C("max_rows_per_file"): rs = rs[: C("max_rows_per_file")]
    for _ in range(int(mult)):
        rows.extend(rs)
    frac = mult - int(mult)
    if frac > 0:
        rr = random.Random(7); rows.extend(rr.sample(rs, int(len(rs) * frac)))
log(f"rows={len(rows)} world={world}")

W = C("weights", {"resp": 1.0, "emo": 1.0, "prof": 1.0, "other": 1.0})
ORDER = C("order", "labels_first")
MAXLEN = C("max_len", 4096)

def encode(r, rng):
    emo_order = EMOTIONS[:] if not C("randomize_emotion_order", True) else rng.sample(EMOTIONS, len(EMOTIONS))
    sid = random_test_id(rng, r["turn"]) if C("random_ids", True) else r["rid"]
    is_aux = r["kind"] == "aux"
    emo = r.get("pseudo_emotion") or r.get("emotion") or "neutral"
    prof = r.get("pseudo_profile") or r.get("profile") or {"personality_traits": [], "interests": [], "style": []}
    obj = target_obj(emo, prof, r["response"], ORDER)
    ttext = target_text(obj)
    enc = tok(ttext, add_special_tokens=False, return_offsets_mapping=True)
    tids = enc["input_ids"] + [IM_END]
    # categorise target tokens by char span
    spans = []
    for field, cat in (("emotion_label", "emo"), ("user_profile", "prof"), ("response_text", "resp")):
        marker = json.dumps(field) + ":"
        s = ttext.index(marker) + len(marker)
        v = json.dumps(obj[field], ensure_ascii=False, separators=(",", ":"))
        spans.append((s, s + len(v), cat))
    wts = []; cats = []
    for (a, b) in enc["offset_mapping"]:
        cat = "other"
        for s, e, c in spans:
            if a < e and b > s: cat = c; break
        cats.append(cat)
    cats.append("other")
    for c in cats:
        w = W[c]
        if is_aux and c in ("emo", "prof"): w = 0.0
        wts.append(w)
    hist = r["history"]
    while True:
        msgs = build_messages(sid, hist, emo_order)
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        if len(pids) + len(tids) <= MAXLEN or len(hist) <= 1:
            break
        hist = hist[2:]  # drop oldest user/assistant pair
    ids = pids + tids
    labels = [-100] * len(pids) + tids
    weights = [0.0] * len(pids) + wts
    catv = [""] * len(pids) + cats
    return ids[:MAXLEN], labels[:MAXLEN], weights[:MAXLEN], catv[:MAXLEN]

# ---------------- model ----------------
model = AutoModelForCausalLM.from_pretrained(C("model_path"), torch_dtype=torch.bfloat16, attn_implementation=C("attn", "sdpa")).to(dev)
model.config.use_cache = False
if C("grad_ckpt", True):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
lcfg = LoraConfig(r=C("lora_r", 64), lora_alpha=C("lora_alpha", 128), lora_dropout=C("lora_dropout", 0.05),
                  target_modules=C("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
                  task_type="CAUSAL_LM")
if C("init_adapter"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, C("init_adapter"), is_trainable=True)
else:
    model = get_peft_model(model, lcfg)
for n, prm in model.named_parameters():
    if prm.requires_grad: prm.data = prm.data.float()
if rank == 0: model.print_trainable_parameters()
inner_model = None
if C("grad_ckpt", True) and C("ckpt_threshold", 0) > 0:
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen3Model":
            inner_model = mod; break
    log(f"dynamic grad ckpt: threshold={C('ckpt_threshold')} found={inner_model is not None}")
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False)

params = [p_ for p_ in model.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=C("lr", 1e-4), weight_decay=C("weight_decay", 0.0), betas=(0.9, 0.999))
epochs = C("epochs", 2); GA = C("grad_accum", 8)
n_per_rank = len(rows) // world
steps_per_epoch = n_per_rank // GA
total_steps = int(steps_per_epoch * epochs)
warm = max(1, int(C("warmup_ratio", 0.03) * total_steps))
def lr_at(s):
    if s < warm: return C("lr", 1e-4) * (s + 1) / warm
    pr = (s - warm) / max(1, total_steps - warm)
    return C("lr", 1e-4) * (C("min_lr_ratio", 0.1) + (1 - C("min_lr_ratio", 0.1)) * 0.5 * (1 + math.cos(math.pi * pr)))
log(f"steps/epoch={steps_per_epoch} total={total_steps} warmup={warm}")
save_points = set()
for e in C("save_epochs", [1, 2, 3]):
    save_points.add(int(round(e * steps_per_epoch)))
save_points.add(total_steps)

def save(tag):
    if rank == 0:
        d = os.path.join(out_dir, tag); model.save_pretrained(d)
        if C("save_bf16", False):
            from safetensors.torch import load_file, save_file
            p_ = os.path.join(d, "adapter_model.safetensors")
            sd = {k: v.to(torch.bfloat16) for k, v in load_file(p_).items()}
            save_file(sd, p_, metadata={"format": "pt"})
        log(f"saved {d}")
    dist.barrier()

step = 0; t0 = time.time(); tokens = 0
acc = {"resp": [0.0, 0.0], "emo": [0.0, 0.0], "prof": [0.0, 0.0], "other": [0.0, 0.0]}
ep = 0; done = False
while not done:
    rng_perm = random.Random(C("seed", 42) * 1000 + ep)
    order = list(range(len(rows))); rng_perm.shuffle(order)
    mine = order[rank::world][:n_per_rank]
    ddp.train()
    for i in range(0, steps_per_epoch * GA, GA):
        if step >= total_steps: done = True; break
        for g in opt.param_groups: g["lr"] = lr_at(step)
        for j in range(GA):
            idx = mine[i + j]
            rng = random.Random(hash((C("seed", 42), ep, idx)) & 0xffffffff)
            ids, labels, wts, cats = encode(rows[idx], rng)
            n_t = sum(1 for v in labels if v != -100)
            K = n_t + 1
            if inner_model is not None:
                inner_model.gradient_checkpointing = len(ids) > C("ckpt_threshold", 0)
            x = torch.tensor([ids], device=dev)
            y = torch.tensor([(labels[1:] + [-100])[-K:]], device=dev)
            w = torch.tensor([(wts[1:] + [0.0])[-K:]], device=dev)
            ctx = ddp.no_sync() if j < GA - 1 else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(input_ids=x, logits_to_keep=K).logits.float()
                nll = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="none")
                wsum = w.sum().clamp_min(1e-6)
                loss = (nll * w.view(-1)).sum() / wsum / GA
                loss.backward()
            with torch.no_grad():
                cl = (cats[1:] + [""])[-K:]
                for k in acc:
                    m = torch.tensor([c == k for c in cl], device=dev)
                    if m.any():
                        acc[k][0] += nll[m].sum().item(); acc[k][1] += m.sum().item()
            tokens += len(ids)
        gn = torch.nn.utils.clip_grad_norm_(params, C("max_grad_norm", 1.0))
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % C("log_every", 10) == 0:
            stats = torch.tensor([v for k in acc for v in acc[k]] + [tokens], device=dev, dtype=torch.float64)
            dist.all_reduce(stats)
            s = stats.tolist(); msg = []
            for qi, k in enumerate(acc):
                msg.append(f"{k}={s[2*qi]/max(1,s[2*qi+1]):.4f}")
            el = time.time() - t0
            log(f"step {step}/{total_steps} ep {step/steps_per_epoch:.2f} lr {lr_at(step):.2e} gn {gn:.3f} " + " ".join(msg) + f" tok/s {s[-1]/el:.0f} elapsed {el/60:.1f}m")
            acc = {k: [0.0, 0.0] for k in acc}
        if step in save_points:
            save(f"ckpt_step{step}_ep{step/steps_per_epoch:.2f}")
    ep += 1
    if step >= total_steps: done = True
log("DONE")
dist.destroy_process_group()
