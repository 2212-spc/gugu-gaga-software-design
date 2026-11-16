"""Split official val by conversation: 2/3 -> joins training (val_trn), 1/3 -> frozen holdout (val_hold)."""
import json, random, sys, os
d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "val_pp.jsonl"))]
aux = [json.loads(l) for l in open(os.path.join(d, "val_aux.jsonl"))]
convs = sorted({r["conv"] for r in rows} | {r["conv"] for r in aux})
rng = random.Random(20261016); rng.shuffle(convs)
hold = set(convs[: len(convs) // 3])
for name, rs in [("pp", rows), ("aux", aux)]:
    for tag, keep in [("val_hold", True), ("val_trn", False)]:
        with open(os.path.join(d, f"{tag}_{name}.jsonl"), "w") as f:
            for r in rs:
                if (r["conv"] in hold) == keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
for fn in sorted(os.listdir(d)):
    print(fn, sum(1 for _ in open(os.path.join(d, fn))))
