import gzip, json, collections, statistics as st, random, math, re, os
# episodes.jsonl.gz is not in the repo; set EPISODES or place it next to this file
EPISODES = os.environ.get("EPISODES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "episodes.jsonl.gz"))
ROWS = [json.loads(l) for l in gzip.open(EPISODES, "rt")]
OK = [r for r in ROWS if r["resolved"] is not None]
S3 = [r for r in OK if r["src"] == "step3"]
PILOT = [r for r in OK if r["src"] != "step3" and not r["src"].startswith("smoke")]
def groups(rows, key=lambda r: (r["src"], r["task"])):
    g = collections.defaultdict(list)
    for r in rows: g[key(r)].append(r)
    return g
def boot(vals, n=2000, seed=0):
    rng = random.Random(seed); k = len(vals); ms = []
    for _ in range(n):
        ms.append(sum(vals[rng.randrange(k)] for _ in range(k)) / k)
    ms.sort(); return ms[int(.025*n)], ms[int(.975*n)]
