"""Weight-average merged checkpoints (uniform 'soup').  usage: python avg_models.py OUT DIR1 DIR2 [DIR3...]"""
import os, shutil, sys, glob
import torch
from safetensors.torch import load_file, save_file
out, dirs = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
for f in os.listdir(dirs[0]):
    if not f.endswith(".safetensors"):
        shutil.copy(os.path.join(dirs[0], f), os.path.join(out, f))
for shard in sorted(glob.glob(os.path.join(dirs[0], "*.safetensors"))):
    name = os.path.basename(shard)
    tensors = [load_file(os.path.join(d, name)) for d in dirs]
    avg = {}
    for k in tensors[0]:
        acc = sum(t[k].float() for t in tensors) / len(tensors)
        avg[k] = acc.to(tensors[0][k].dtype)
    save_file(avg, os.path.join(out, name), metadata={"format": "pt"})
    print("averaged", name, flush=True)
print("done ->", out)
