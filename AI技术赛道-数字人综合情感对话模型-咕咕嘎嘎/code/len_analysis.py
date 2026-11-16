import json, sys, statistics as st
refs = {json.loads(l)["rid"]: json.loads(l) for l in open(sys.argv[1])}
P = [json.loads(l) for l in open(sys.argv[2])]
pairs = [(len(refs[p["rid"]]["response"]), len(p["pred"]["response_text"])) for p in P]
for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 400), (400, 10000)]:
    sel = [(r, h) for r, h in pairs if lo <= r < hi]
    if sel:
        print(f"ref len [{lo},{hi}) n={len(sel)} ref_med={st.median(r for r,_ in sel):.0f} hyp_med={st.median(h for _,h in sel):.0f}")
print("corr", round(st.correlation([r for r, _ in pairs], [h for _, h in pairs]), 3))
