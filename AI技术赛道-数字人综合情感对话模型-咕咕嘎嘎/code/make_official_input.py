"""Convert point rows to the official test-input jsonl (id, conversation_id, target_user_turn_id, history)."""
import json, sys
inp, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
with open(out, "w") as f:
    for i, l in enumerate(open(inp)):
        if n and i >= n: break
        r = json.loads(l)
        num = r["conv"].split("_")[-1]
        hist = [{"turn_id": k + 1, "role": t["role"], "content": t["content"]} for k, t in enumerate(r["history"])]
        f.write(json.dumps({"id": f"test_{num}_t{r['turn']}", "conversation_id": f"test_conv_{num}", "target_user_turn_id": r["turn"], "history": hist, "_rid": r["rid"]}, ensure_ascii=False) + "\n")
