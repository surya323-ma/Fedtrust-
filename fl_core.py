"""FedTrust core: non-IID hospital simulation, FedAvg / FedProx / Adaptive FL,
differential privacy, top-k compression, permutation-importance XAI, client audit.
Pure NumPy MLP (no GPU, small Docker image)."""
import time, json, logging
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

log = logging.getLogger("fl")
CLIENTS = ["Hospital A", "Hospital B", "Hospital C", "Hospital D", "Hospital E"]
SIZES = [30, 32, 16, 1]

# ---------- data: Dirichlet label skew => non-IID + unequal sizes ----------
def _split(y, props, rng):
    idx = [[] for _ in props[0]]
    for c, p in zip((0, 1), props):
        ids = rng.permutation(np.where(y == c)[0])
        cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
        for k, part in enumerate(np.split(ids, cuts)):
            idx[k] += part.tolist()
    return [np.array(i) for i in idx]

def load_data(alpha=0.3, seed=0, k=5, scenario="label"):
    d = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25,
                                          stratify=d.target, random_state=seed)
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - m) / s, (Xte - m) / s
    rng = np.random.default_rng(seed)
    while True:  # resample until every hospital has enough records
        if scenario in ("iid", "feature", "concept"): props = [np.ones(k) / k] * 2
        elif scenario == "quantity": p = rng.dirichlet([alpha] * k); props = [p, p]
        else: props = [rng.dirichlet([alpha] * k) for _ in (0, 1)]
        tr, te = _split(ytr, props, rng), _split(yte, props, rng)
        if min(map(len, tr)) >= 12 and min(map(len, te)) >= 4:
            break
    cl = [dict(name=CLIENTS[i], Xtr=Xtr[tr[i]], ytr=ytr[tr[i]], Xte=Xte[te[i]], yte=yte[te[i]])
          for i in range(k)]
    if scenario == "feature":      # each hospital's instruments shift the measurements
        for c in cl:
            b = rng.normal(0, 0.7, Xtr.shape[1]); c["Xtr"] = c["Xtr"] + b; c["Xte"] = c["Xte"] + b
    if scenario == "concept":      # last two hospitals label a region of feature 0 differently
        for c in cl[-2:]:
            for kx, ky in (("Xtr", "ytr"), ("Xte", "yte")):
                c[ky] = np.where(c[kx][:, 0] > 0.5, 1 - c[ky], c[ky])
    Xte, yte = np.vstack([c["Xte"] for c in cl]), np.concatenate([c["yte"] for c in cl])
    return cl, Xte, yte, [f.replace(" ", "_") for f in d.feature_names]

# ---------- model: 30-32-16-1 MLP with manual backprop ----------
def init(seed=0):
    rng, parts = np.random.default_rng(seed), []
    for i, o in zip(SIZES[:-1], SIZES[1:]):
        parts += [rng.normal(0, np.sqrt(2 / i), (i, o)).ravel(), np.zeros(o)]
    return np.concatenate(parts)

def unpack(w):
    out, p = [], 0
    for i, o in zip(SIZES[:-1], SIZES[1:]):
        out.append((w[p:p + i * o].reshape(i, o), w[p + i * o:p + i * o + o])); p += i * o + o
    return out

def forward(w, X):
    a, L = [X], unpack(w)
    for j, (W, b) in enumerate(L):
        z = a[-1] @ W + b
        a.append(1 / (1 + np.exp(-np.clip(z, -30, 30))) if j == len(L) - 1 else np.maximum(z, 0))
    return a

def predict(w, X): return forward(w, X)[-1].ravel()

def loss_grad(w, X, y):
    a = forward(w, X); p = a[-1].ravel().clip(1e-7, 1 - 1e-7); n = len(y)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    d, L, g = ((p - y) / n)[:, None], unpack(w), []
    for j in range(len(L) - 1, -1, -1):
        g = [(a[j].T @ d).ravel(), d.sum(0)] + g
        if j > 0: d = (d @ L[j][0].T) * (a[j] > 0)
    return loss, np.concatenate(g)

def local_train(w, wg, X, y, epochs, lr, bs, mu, rng, corr=0.0):
    w = w.copy()
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), bs):
            b = order[s:s + bs]
            _, g = loss_grad(w, X[b], y[b])
            w -= lr * (g + mu * (w - wg) - corr)   # mu>0: FedProx; corr: SCAFFOLD drift correction
    return w

def metrics(w, X, y):
    p = predict(w, X); yh = (p > .5).astype(int)
    tp, fp, fn = ((yh == 1) & (y == 1)).sum(), ((yh == 1) & (y == 0)).sum(), ((yh == 0) & (y == 1)).sum()
    ll = -np.mean(y * np.log(p.clip(1e-7, 1)) + (1 - y) * np.log((1 - p).clip(1e-7, 1)))
    return dict(acc=float((yh == y).mean()), f1=float(2 * tp / max(2 * tp + fp + fn, 1)), loss=float(ll))

# ---------- XAI: permutation importance + cross-client consistency ----------
def perm_importance(w, X, y, rng, reps=3):
    base, imp = metrics(w, X, y)["loss"], np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(reps):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            imp[j] += metrics(w, Xp, y)["loss"] - base
    return imp / reps

def _rank(a): return np.argsort(np.argsort(a)).astype(float)
def spearman(a, b):
    ra, rb = _rank(a) - _rank(a).mean(), _rank(b) - _rank(b).mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else 0.0

# ---------- privacy attack: loss-threshold membership inference ----------
def sample_loss(w, X, y):
    p = predict(w, X).clip(1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def auc(pos, neg):
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def mia_auc(w, cl, Xte, yte, rng):
    """0.5 = attacker cannot tell training records from unseen ones; higher = leakage."""
    X, y = np.vstack([c["Xtr"] for c in cl]), np.concatenate([c["ytr"] for c in cl])
    n = min(len(y), len(yte)); i = rng.choice(len(y), n, replace=False)
    return auc(-sample_loss(w, X[i], y[i]), -sample_loss(w, Xte[:n], yte[:n]))

def logit(w, X):
    h = X
    for W, b in unpack(w)[:-1]: h = np.maximum(h @ W + b, 0)
    W, b = unpack(w)[-1]
    return (h @ W + b).ravel()

def explain_patient(w, x, feats):
    """Occlusion: change in log-odds of benign when one feature is set to the population mean (0 after scaling)."""
    p, z0, eff = float(predict(w, x[None])[0]), float(logit(w, x[None])[0]), []
    for j in range(len(x)):
        xo = x.copy(); xo[j] = 0.0
        eff.append(z0 - float(logit(w, xo[None])[0]))
    top = np.argsort(np.abs(eff))[::-1][:6]
    return p, [dict(feature=feats[j], value=float(x[j]), effect=float(eff[j])) for j in top]

# ---------- privacy accounting (indicative upper bound) ----------
def eps_estimate(sigma, rounds, delta=1e-5):
    """Gaussian mechanism per round + advanced composition, no subsampling amplification."""
    if sigma <= 0: return None
    e = np.sqrt(2 * np.log(1.25 / delta)) / sigma
    tot = e * np.sqrt(2 * rounds * np.log(1 / delta)) + rounds * e * (np.exp(min(e, 50)) - 1)
    return round(float(min(tot, 1e4)), 2)

# ---------- heterogeneity, calibration, counterfactuals ----------
def heterogeneity(cl):
    P = np.array([[1 - c["ytr"].mean(), c["ytr"].mean()] for c in cl]).clip(1e-9); M = P.mean(0)
    kl = lambda p, q: (p * np.log(p / q)).sum()
    js = float(np.mean([.5 * kl(p, (p + M) / 2) + .5 * kl(M, (p + M) / 2) for p in P]))
    n = np.sort([len(c["ytr"]) for c in cl]).astype(float); i = np.arange(1, len(n) + 1)
    gini = float((2 * (i * n).sum() / (len(n) * n.sum())) - (len(n) + 1) / len(n))
    fm = np.array([c["Xtr"].mean(0) for c in cl])
    fs = float(np.mean([np.linalg.norm(fm[p] - fm[q]) for p in range(len(cl)) for q in range(p + 1, len(cl))]) / np.sqrt(fm.shape[1]))
    return dict(label_divergence=js, size_gini=gini, feature_shift=fs)

def ece(w, X, y, bins=10):
    p = predict(w, X); conf = np.maximum(p, 1 - p); ok = (p > .5).astype(int) == y; e = 0.0
    for lo in np.linspace(.5, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + .5 / bins)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)

def counterfactual(w, x, feats, step=0.25, max_steps=80):
    """Greedy: smallest feature moves (in scaled units) that flip the predicted class."""
    z0 = float(logit(w, x[None])[0]); tgt = -np.sign(z0); cur, E = x.copy(), np.eye(len(x)) * step
    for _ in range(max_steps):
        if np.sign(float(logit(w, cur[None])[0])) == tgt: break
        gains = np.concatenate([tgt * logit(w, cur + E), tgt * logit(w, cur - E)]); j = int(np.argmax(gains))
        cur = cur + (E[j] if j < len(x) else -E[j - len(x)])
    ok = bool(np.sign(float(logit(w, cur[None])[0])) == tgt); ch = cur - x
    return ok, [dict(feature=feats[j], frm=float(x[j]), to=float(cur[j])) for j in np.argsort(-np.abs(ch))[:5] if abs(ch[j]) > 1e-9]

# ---------- federated training ----------
def run(algo, cfg, data, emit=lambda **k: None):
    cl, Xte, yte, feats = data
    rng, w = np.random.default_rng(cfg["seed"]), init(cfg["seed"])
    d, k = len(w), len(cl)
    n = np.array([len(c["ytr"]) for c in cl], float)
    drift, hist, comm, flops, t_all = np.ones(k), [], 0, 0.0, time.time()
    dp, bad = cfg["sigma"] > 0, set(range(k - int(cfg["n_bad"]), k))
    c_glob, c_loc, m1, m2, util = np.zeros(d), [np.zeros(d) for _ in range(k)], np.zeros(d), np.zeros(d), np.ones(k)
    det, sec_err, prev_imp, drifts = dict(bf=0, bs=0, gf=0, gs=0), 0.0, None, []
    sub = np.random.default_rng(0).permutation(len(yte))[:80]
    agg_mode = "mean" if cfg["secure"] else cfg["agg"]      # secure aggregation hides individual updates
    for r in range(1, cfg["rounds"] + 1):
        t0 = time.time()
        pr = util / util.sum() if cfg["select"] == "utility" else None
        sel = sorted(rng.choice(k, max(2, int(round(cfg["frac"] * k))), replace=False, p=pr).tolist())
        sel = [i for i in sel if rng.random() > cfg["flaky"]] or sel[:1]      # unreliable hospitals
        D, gl, nrm, dc = {}, {}, {}, {}
        for i in sel:
            c = cl[i]
            mu = 0.0 if algo in ("fedavg", "fedadam", "scaffold") else cfg["mu"] * (drift[i] if algo == "adaptive" else 1.0)
            gl[i] = loss_grad(w, c["Xtr"], c["ytr"])[0]
            corr = (c_loc[i] - c_glob) if algo == "scaffold" else 0.0
            dl = local_train(w, w, c["Xtr"], c["ytr"], cfg["epochs"], cfg["lr"], 32, mu, rng, corr) - w
            if algo == "scaffold":
                new_c = c_loc[i] - c_glob - dl / (cfg["epochs"] * int(np.ceil(n[i] / 32)) * cfg["lr"])
                dc[i], c_loc[i] = new_c - c_loc[i], new_c; comm += d * 8
            if i in bad: dl = -5.0 * dl                                       # model-poisoning attack
            nrm[i] = np.linalg.norm(dl); flops += 6 * d * n[i] * cfg["epochs"]
            if dp: dl = dl * min(1.0, cfg["clip"] / (nrm[i] + 1e-12))
            if cfg["topk"] < 1:
                m = max(1, int(cfg["topk"] * d)); keep = np.argpartition(np.abs(dl), -m)[-m:]
                z = np.zeros(d); z[keep] = dl[keep]; dl = z; comm += m * 8
            else: comm += d * 4
            comm += d * 4; D[i] = dl
        Ds, ids = np.stack([D[i] for i in sel]), sel
        med, mn = np.median(Ds, 0), np.median([nrm[i] for i in ids]) + 1e-12
        for i in ids:                                                         # poisoning detection (report only)
            cos = D[i] @ med / (np.linalg.norm(D[i]) * np.linalg.norm(med) + 1e-12)
            key = "b" if i in bad else "g"; det[key + "s"] += 1; det[key + "f"] += int(cos < 0 or nrm[i] > 3 * mn)
        a = n[ids] * (1 + np.array([gl[i] for i in ids])) / (1 + drift[ids]) if algo == "adaptive" else n[ids].copy()
        a /= a.sum()
        if agg_mode == "median": agg = np.median(Ds, 0)
        elif agg_mode == "trimmed":
            t = max(1, int(.2 * len(ids))) if len(ids) > 2 else 0; agg = np.sort(Ds, 0)[t:len(ids) - t].mean(0)
        else:
            wd = a[:, None] * Ds
            if cfg["secure"]:                                                 # pairwise masks cancel in the sum
                mk = wd.copy()
                for p in range(len(ids)):
                    for q in range(p + 1, len(ids)):
                        v = rng.normal(0, 1, d); mk[p] += v; mk[q] -= v
                sec_err = max(sec_err, float(np.abs(mk.sum(0) - wd.sum(0)).max())); agg = mk.sum(0)
            else: agg = wd.sum(0)
        if dp: agg = agg + rng.normal(0, cfg["sigma"] * cfg["clip"] * (a.max() if agg_mode == "mean" else 1.0), d)
        if algo == "scaffold": c_glob = c_glob + len(ids) / k * np.mean([dc[i] for i in ids], 0)
        if algo == "fedadam":
            m1, m2 = .9 * m1 + .1 * agg, .99 * m2 + .01 * agg ** 2; w = w + cfg["slr"] * m1 / (np.sqrt(m2) + 1e-3)
        else: w = w + agg
        nz = np.array([nrm[i] for i in ids]); drift[ids] = nz / (nz.mean() + 1e-12)
        for i in ids: util[i] = gl[i] + 0.05
        g = metrics(w, Xte, yte); accs = [metrics(w, c["Xte"], c["yte"])["acc"] for c in cl]; xd = None
        if r == 1 or r % 5 == 0:                                              # explanation drift between snapshots
            imp = perm_importance(w, Xte[sub], yte[sub], rng, 1)
            if prev_imp is not None: xd = spearman(imp, prev_imp); drifts.append(xd)
            prev_imp = imp
        h = dict(round=r, acc=g["acc"], loss=g["loss"], worst=min(accs), sec=round(time.time() - t0, 4), comm=comm, active=len(ids), xdrift=xd)
        hist.append(h); emit(algo=algo, **h)
    audit = []
    for c in cl:
        m = metrics(w, c["Xte"], c["yte"]); wp = local_train(w, w, c["Xtr"], c["ytr"], 5, cfg["lr"], 32, 0.0, rng)
        audit.append(dict(name=c["name"], n=len(c["ytr"]), pos=float(c["ytr"].mean()), acc=m["acc"], f1=m["f1"], pers_acc=metrics(wp, c["Xte"], c["yte"])["acc"]))
    pooled = perm_importance(w, Xte, yte, rng)
    cimp = [perm_importance(w, c["Xte"], c["yte"], rng) for c in cl]
    cons = [spearman(ci, pooled) for ci in cimp]
    top = lambda v: set(np.argsort(v)[-5:])
    return dict(history=hist, audit=audit, features=feats, pooled=pooled.tolist(), client_imp=[x.tolist() for x in cimp],
                consistency=cons, consistency_mean=float(np.mean(cons)),
                top5_overlap=float(np.mean([len(top(ci) & top(pooled)) / 5 for ci in cimp])),
                final=hist[-1], comm_mb=comm / 1e6, gflops=flops / 1e9, seconds=time.time() - t_all,
                eps=eps_estimate(cfg["sigma"], cfg["rounds"]), params=d, mia_auc=mia_auc(w, cl, Xte, yte, rng), w=w, frac=cfg.get("frac", 1.0),
                ece=ece(w, Xte, yte), pers_gain=float(np.mean([x["pers_acc"] - x["acc"] for x in audit])),
                det_recall=det["bf"] / det["bs"] if det["bs"] else None, det_fpr=det["gf"] / max(det["gs"], 1),
                sec_err=sec_err if cfg["secure"] else None, xstab=min(drifts) if drifts else None, agg=agg_mode)

def central_baseline(cfg, data):
    cl, Xte, yte, _ = data
    X, y = np.vstack([c["Xtr"] for c in cl]), np.concatenate([c["ytr"] for c in cl])
    w = local_train(init(cfg["seed"]), init(cfg["seed"]), X, y, cfg["rounds"] * cfg["epochs"], cfg["lr"], 32, 0, np.random.default_rng(1))
    return metrics(w, Xte, yte)["acc"]
