"""Measure incremental information on held-out games. No model enters search."""
from collections import Counter, defaultdict
import json
from math import fsum, sqrt, tanh
from statistics import mean

if __package__:
    from .strategy_features import BASE, FAMILIES
else:
    from strategy_features import BASE, FAMILIES


def load(path):
    sets = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line in source:
            r = json.loads(line)
            r["early_engine"] = (2 * r["candidate"] - 1) * r["source"].startswith("v3/")
            r["loss_gap"] = r["safe"] - (r["legal"] - r["opp_legal"])
            r["saturation"] = tanh(r["static"] / 450)
            r["late_score"] = (r["ply"] - 24) * r["saturation"]
            sets[r["split"]].append(r)
    return sets


def solve(a, b):
    """Cholesky solve for the regularized normal equations."""
    n = len(b)
    l = [[0.] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            t = a[i][j] - sum(l[i][k] * l[j][k] for k in range(j))
            l[i][j] = sqrt(t) if i == j else t / l[j][j]
    for i in range(n):
        b[i] = (b[i] - sum(l[i][k] * b[k] for k in range(i))) / l[i][i]
    for i in reversed(range(n)):
        b[i] = (b[i] - sum(l[k][i] * b[k] for k in range(i + 1, n))) / l[i][i]
    return b


def weights(rows):
    counts = Counter(r["key"] for r in rows)
    return [1 / counts[r["key"]] for r in rows]


def delta(rows, w, old, new):
    # Equal total weight per position, sandwich SE with opening as the cluster.
    diffs = defaultdict(float)
    total = defaultdict(float)
    for r, z, a, b in zip(rows, w, old, new, strict=True):
        diffs[r["cluster"]] += z * ((r["y"] - a)**2 - (r["y"] - b)**2)
        total[r["cluster"]] += z
    n, den = len(total), fsum(w)
    gain = fsum(diffs.values()) / den
    if n <= 1:
        return dict(gain=gain, ci95=None)
    se = sqrt(n / (n - 1) * sum((diffs[k] - gain * t)**2 for k, t in total.items())) / den
    return dict(gain=gain, ci95=[gain - 1.96 * se, gain + 1.96 * se])


def compare(data, quiet=False):
    base = (*BASE, "saturation", "late_score", "early_engine")
    extras = tuple(key for names in FAMILIES.values() for key in names)
    fields = base + extras + ("loss_gap",)
    sets = {k: [r for r in records if not quiet or
                (not r["wins"] and not r["opp_wins"] and r["us_safe"] and r["them_safe"])]
            for k, records in data.items()}
    rows = sets["dev"]
    w = weights(rows)
    den = fsum(w)
    y0 = fsum(z * row["y"] for z, row in zip(w, rows)) / den
    def col(key):
        mid = fsum(z * row[key] for z, row in zip(w, rows)) / den
        scale = sqrt(fsum(z * (row[key] - mid)**2 for z, row in zip(w, rows)) / den)
        return mid, max(1e-6, scale)
    stats = {k: col(k) for k in fields}
    def design(samples):
        return {k: [(r[k] - mid) / scale for r in samples] for k, (mid, scale) in stats.items()}
    x = design(rows)
    gram, rhs = {}, {}
    for i, k in enumerate(fields):
        wx = [v * z for v, z in zip(x[k], w)]
        rhs[k] = fsum(v * (r["y"] - y0) for v, r in zip(wx, rows))
        for j in fields[:i+1]:
            v = fsum(a * b for a, b in zip(wx, x[j]))
            gram[k, j] = gram[j, k] = v + (den * 0.01 if j == k else 0)
    def fit(names):
        return dict(zip(names, solve([[gram[k, j] for j in names] for k in names],
                                     [rhs[k] for k in names])))
    variants = dict(base=(), **FAMILIES, together=extras)
    # Exploratory breakdown. These are not extra primary families.
    for key in (*FAMILIES["defence"], "loss_gap"):
        variants["only_" + key] = (key,)
    models = {name: fit(base + keys) for name, keys in variants.items()}
    results = {"dev": dict(n=len(rows), boards=round(den), clusters=len({r["cluster"] for r in rows})),
               "coefficients": {name: {k: models[name][k] for k in keys} for name, keys in variants.items()}}
    for tag in ("check", "clock"):
        test = sets[tag]
        z = design(test)
        w = weights(test)
        def predict(model):
            return [min(1, max(0, y0 + sum(v * z[k][i] for k, v in model.items())))
                    for i in range(len(test))]
        old = predict(models["base"])
        results[tag] = dict(n=len(test), boards=round(fsum(w)), clusters=len({r["cluster"] for r in test}),
                            mse=fsum(t * (r["y"]-v)**2 for r,t,v in zip(test,w,old))/fsum(w),
                            comparisons={k: delta(test, w, old, predict(m))
                                         for k, m in models.items() if k != "base"})
    return results


def run(path, out):
    data = load(path)
    result = {key: compare(data, flag) for key, flag in (("all", False), ("quiet", True))}
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    for k, r in result.items():
        print(k, r["dev"])
        for name, row in r["clock"]["comparisons"].items():
            print(name, *[tuple(round(1000 * v, 3) for v in (d["gain"], *d["ci95"]))
                          for d in [r["check"]["comparisons"][name], row]])
