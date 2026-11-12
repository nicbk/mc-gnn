"""Results tables for the report, computed from the stored per-trial results."""
import json, sys, itertools
sys.path.insert(0, "src")
from mcgnn.evaluation.stats import wilson_interval, mcnemar_exact

S = sys.argv[1]
E5 = {"A": "outputs/e5/qwen_dense_r4", "B": "outputs/e5/qwen_transformer_r4",
      "test1": "outputs/e5/qwen_dense_phrases_r4", "test2": "outputs/e5/qwen_transformer_commands_r4"}
PROP = {e: f"{S}/proposal_eval/{e}" for e in ["1", "2", "2a", "3", "3a", "4", "5", "5a"]}

def load(d):
    rows = [json.loads(l) for l in open(f"{d}/results.jsonl") if l.strip()]
    trials = {}
    for r in rows:
        key = (r["event_key"].split(":")[1], r["index"])
        assert key not in trials, f"duplicate {key} in {d}"
        trials[key] = r
    return trials

def won(r, cap=None):
    return bool(r["success"]) and (cap is None or r["steps"] <= cap)

data = {**{k: load(v) for k, v in E5.items()}, **{k: load(v) for k, v in PROP.items()}}
for name, t in data.items():
    for task in ("sheep", "zombie"):
        idx = sorted(i for (tk, i) in t if tk == task)
        assert idx == list(range(30)), (name, task, idx[:5], len(idx))
print("every arm: sheep and zombie trials 0-29, no duplicates")

out = {}
for name, t in data.items():
    res = {}
    for task in ("sheep", "zombie", "crafting_table"):
        tr = [r for (tk, i), r in t.items() if tk == task]
        if not tr: continue
        for cap in (None, 300 if task != "crafting_table" else 400):
            k = sum(won(r, cap) for r in tr); n = len(tr)
            res[(task, cap)] = (k, n, *wilson_interval(k, n))
    for cap in (None, 300):
        tr = [r for (tk, i), r in t.items() if tk in ("sheep", "zombie")]
        k = sum(won(r, cap) for r in tr); res[("both", cap)] = (k, len(tr), *wilson_interval(k, len(tr)))
    # mean ticks to kill among successes (600 budget)
    for task in ("sheep", "zombie"):
        s = [r["steps"] for (tk, i), r in t.items() if tk == task and r["success"]]
        res[(task, "ticks")] = sum(s) / len(s) if s else None
    out[name] = res

def pair(a, b, tasks, cap):
    oa = ob = both = 0
    for task in tasks:
        for i in range(30):
            wa, wb = won(data[a][(task, i)], cap), won(data[b][(task, i)], cap)
            oa += wa and not wb; ob += wb and not wa; both += wa and wb
    return oa, ob, both, mcnemar_exact(oa, ob)

json.dump({n: {f"{k[0]}|{k[1]}": v for k, v in r.items()} for n, r in out.items()}, open(f"{S}/tables_out.json", "w"))
for n, r in out.items():
    print(n, {f"{k[0]}@{k[1]}": (v if not isinstance(v, tuple) else f"{v[0]}/{v[1]} [{v[2]:.2f},{v[3]:.2f}]") for k, v in r.items()})
pairs = {}
def record(a, b):
    pairs[(a, b)] = {f"{t}@{c}": pair(a, b, ts, c) for t, ts in (("sheep", ["sheep"]), ("zombie", ["zombie"]), ("both", ["sheep", "zombie"])) for c in (None, 300)}
for a, b in itertools.combinations(["A", "B", "test1", "test2"], 2): record(a, b)
for a, b in itertools.combinations(["1", "2", "2a", "3", "3a", "4", "5", "5a"], 2): record(a, b)
json.dump({f"{a}|{b}": v for (a, b), v in pairs.items()}, open(f"{S}/pairs_out.json", "w"))
for (a, b), v in pairs.items():
    if a in "A B test1 test2".split() or (a, b) in [("2","5"),("2a","5a"),("2","3"),("2a","3a"),("2","4"),("1","2"),("1","5"),("3","5"),("2","2a"),("5","5a")]:
        print(a, "vs", b, {k: f"{x[0]}/{x[1]} p={x[3]:.3g}" for k, x in v.items()})
