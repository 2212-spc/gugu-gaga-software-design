import json, sys, collections
refs = {json.loads(l)["rid"]: json.loads(l) for l in open(sys.argv[1])}
P = [json.loads(l) for l in open(sys.argv[2])]
gold = collections.Counter(); pred = collections.Counter(); conf = collections.Counter(); hit = collections.Counter()
for p in P:
    g = refs[p["rid"]]["emotion"]; e = p["pred"]["emotion_label"]
    gold[g] += 1; pred[e] += 1
    if g == e: hit[g] += 1
    else: conf[(g, e)] += 1
print("label  gold  pred  recall")
for k, v in gold.most_common():
    print(f"{k:13s} {v:4d} {pred[k]:4d} {hit[k]/v:.2f}")
print("top confusions (gold->pred):", conf.most_common(12))
