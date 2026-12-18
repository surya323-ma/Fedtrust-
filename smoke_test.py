import fl_core as fc
base = dict(rounds=12, epochs=2, lr=0.05, mu=0.05, sigma=0.0, clip=1.0, topk=1.0, frac=1.0, seed=0, n_bad=0, flaky=0.0, slr=0.03, agg="mean", select="random", secure=False)
for sc in ("label", "iid", "quantity", "feature", "concept"):
    d = fc.load_data(0.3, 0, 5, sc); print(sc, {k: round(v, 3) for k, v in fc.heterogeneity(d[0]).items()})
d = fc.load_data(0.3, 0)
for a in ("fedavg", "fedprox", "adaptive", "scaffold", "fedadam"):
    r = fc.run(a, base, d); print(a, round(r["final"]["acc"], 3), round(r["final"]["worst"], 3), round(r["ece"], 3), round(r["pers_gain"], 3)); assert r["final"]["acc"] > 0.8
atk = dict(base, n_bad=1)
for g in ("mean", "median", "trimmed"):
    r = fc.run("fedavg", dict(atk, agg=g), d); print("attack", g, round(r["final"]["acc"], 3), "recall", r["det_recall"], "fpr", round(r["det_fpr"], 2))
r = fc.run("fedavg", dict(base, secure=True, flaky=0.3, select="utility"), d); print("secure err", r["sec_err"], round(r["final"]["acc"], 3)); assert r["sec_err"] < 1e-9
print("OK")
