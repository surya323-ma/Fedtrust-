import os, json, time, logging, threading, collections
from flask import Flask, jsonify, request, render_template, send_file
import fl_core as fc

os.makedirs("logs", exist_ok=True)
LOGFILE = "logs/fl.jsonl"
class Mem(logging.Handler):
    def __init__(s): super().__init__(); s.q = collections.deque(maxlen=400)
    def emit(s, r): s.q.append(r.getMessage())
mem = Mem()
fh = logging.FileHandler(LOGFILE); 
for h in (mem, fh): fc.log.addHandler(h)
fc.log.setLevel(logging.INFO)

app = Flask(__name__)
M = {}  # non-JSON state: data + trained models
H = []  # experiment history
S = dict(hetero=None, running=False, progress=0, results=None, partition=None, baseline=None, error=None, cfg=None)
LIM = dict(rounds=(5, 100), epochs=(1, 10), lr=(0.005, 0.3), mu=(0, 1), alpha=(0.05, 5), sigma=(0, 5), clip=(0.05, 10), topk=(0.02, 1), frac=(0.4, 1), n_bad=(0, 2), flaky=(0, 0.6), slr=(0.003, 0.3))

def event(**k): fc.log.info(json.dumps(dict(ts=round(time.time(), 2), **k)))

def clean(b):
    cfg = dict(algos=["fedavg", "fedprox", "adaptive"], rounds=30, epochs=3, lr=0.05, mu=0.05, alpha=0.3, sigma=0.0, clip=1.0, topk=1.0, frac=1.0, seed=0, n_bad=0, flaky=0.0, slr=0.03, scenario="label", agg="mean", select="random", secure=False)
    for k, (lo, hi) in LIM.items():
        try: cfg[k] = type(cfg[k])(min(hi, max(lo, float(b.get(k, cfg[k])))))
        except (TypeError, ValueError): pass
    a = [x for x in b.get("algos", cfg["algos"]) if x in ("fedavg", "fedprox", "adaptive", "scaffold", "fedadam")]
    cfg["algos"] = a or cfg["algos"]
    for k, ok in ("scenario", ("label", "iid", "quantity", "feature", "concept")), ("agg", ("mean", "median", "trimmed")), ("select", ("random", "utility")):
        if b.get(k) in ok: cfg[k] = b[k]
    cfg["secure"] = bool(b.get("secure", False))
    return cfg

def job(cfg):
    try:
        event(type="start", cfg=cfg)
        data = fc.load_data(cfg["alpha"], cfg["seed"], 5, cfg["scenario"]); M.update(data=data, models={}); S["hetero"] = fc.heterogeneity(data[0])
        S["partition"] = [dict(name=c["name"], n=len(c["ytr"]), pos=float(c["ytr"].mean())) for c in data[0]]
        S["baseline"] = fc.central_baseline(cfg, data); res = {}
        for i, al in enumerate(cfg["algos"]):
            res[al] = fc.run(al, cfg, data, emit=lambda **k: event(type="round", **k) if k["round"] % 5 == 0 or k["round"] == 1 else None)
            M["models"][al] = res[al].pop("w")
            event(type="done", algo=al, acc=res[al]["final"]["acc"], mia=round(res[al]["mia_auc"], 3), mb=round(res[al]["comm_mb"], 3))
            S["progress"] = (i + 1) / len(cfg["algos"]); S["results"] = dict(res)
        H.append(dict(t=time.strftime("%H:%M:%S"), scenario=cfg["scenario"], agg=cfg["agg"], sigma=cfg["sigma"], n_bad=cfg["n_bad"], topk=cfg["topk"],
                      res={al: dict(acc=r["final"]["acc"], worst=r["final"]["worst"], mia=r["mia_auc"], mb=r["comm_mb"]) for al, r in res.items()}))
        del H[:-30]
    except Exception as e:
        S["error"] = str(e); event(type="error", msg=str(e))
    finally: S["running"] = False

@app.get("/")
def index(): return render_template("index.html")
@app.get("/healthz")
def health(): return "ok"
@app.post("/api/run")
def run():
    if S["running"]: return jsonify(error="A run is already in progress"), 409
    cfg = clean(request.get_json(silent=True) or {})
    S.update(running=True, progress=0, results=None, error=None, cfg=cfg)
    threading.Thread(target=job, args=(cfg,), daemon=True).start()
    return jsonify(ok=True, cfg=cfg)
@app.get("/api/status")
def status(): return jsonify(**S, logs=list(mem.q)[-60:])
@app.get("/api/export")
def export(): return app.response_class(json.dumps(S["results"]), mimetype="application/json", headers={"Content-Disposition": "attachment; filename=fedtrust_results.json"})
@app.get("/api/patient")
def patient():
    a = request.args.get("algo")
    if a not in M.get("models", {}): return jsonify(error="Run an experiment first"), 404
    _, Xte, yte, feats = M["data"]; i = int(request.args.get("i", 0)) % len(yte)
    p, top = fc.explain_patient(M["models"][a], Xte[i], feats)
    event(type="predict", algo=a, index=i, p_benign=round(p, 3))
    return jsonify(uncertain=bool(abs(p - .5) < .15), index=i, total=len(yte), p_benign=p, true="benign" if yte[i] == 1 else "malignant", top=top)

@app.get("/api/counterfactual")
def counterfactual():
    a = request.args.get("algo")
    if a not in M.get("models", {}): return jsonify(error="Run an experiment first"), 404
    _, Xte, yte, feats = M["data"]; i = int(request.args.get("i", 0)) % len(yte)
    ok, ch = fc.counterfactual(M["models"][a], Xte[i], feats)
    return jsonify(index=i, flipped=ok, changes=ch)

@app.get("/api/history")
def history(): return jsonify(H)

@app.get("/api/report.md")
def report():
    if not S["results"]: return jsonify(error="No results yet"), 404
    c, h = S["cfg"], S["hetero"] or {}
    f = lambda v, p=2: "n/a" if v is None else f"{v:.{p}f}"
    L = ["# FedTrust federated model audit", "", f"Scenario: {c['scenario']} (alpha={c['alpha']}), rounds={c['rounds']}, aggregation={c['agg']}, noise sigma={c['sigma']}, clip={c['clip']}, kept weights={c['topk']:.0%}, participation={c['frac']:.0%}, unreliable={c['flaky']:.0%}, malicious hospitals={c['n_bad']}, secure aggregation={c['secure']}",
         f"Heterogeneity: label divergence {f(h.get('label_divergence'), 3)}, size Gini {f(h.get('size_gini'), 3)}, feature shift {f(h.get('feature_shift'), 3)}", f"Centralised reference accuracy: {S['baseline']:.3f}", "",
         "## Accuracy, cost and privacy", "| Method | Accuracy | Weakest hospital | MB sent | GFLOP | Epsilon | Attack AUC |", "|---|---|---|---|---|---|---|"]
    for a, x in S["results"].items():
        L.append(f"| {a} | {x['final']['acc']:.3f} | {x['final']['worst']:.3f} | {x['comm_mb']:.2f} | {x['gflops']:.2f} | {x['eps'] if x['eps'] is not None else 'off'} | {x['mia_auc']:.2f} |")
    L += ["", "## Fairness, reliability and explanations", "| Method | Hospital accuracy gap | Calibration error | Personalisation gain | Poison detection recall | False alarms | Explanation agreement | Explanation stability |", "|---|---|---|---|---|---|---|---|"]
    for a, x in S["results"].items():
        gap = max(t["acc"] for t in x["audit"]) - min(t["acc"] for t in x["audit"])
        L.append(f"| {a} | {gap:.3f} | {x['ece']:.3f} | {x['pers_gain']:+.3f} | {f(x['det_recall'])} | {f(x['det_fpr'])} | {x['consistency_mean']:.2f} | {f(x['xstab'])} |")
    L += ["", "Attack AUC 0.50 means a membership-inference attacker cannot separate training from unseen records. Epsilon is an indicative upper bound. Detection and secure aggregation are simulations, not a security proof."]
    return app.response_class("\n".join(L), mimetype="text/markdown", headers={"Content-Disposition": "attachment; filename=fedtrust_audit.md"})

@app.get("/api/logs.jsonl")
def logs(): return send_file(LOGFILE, as_attachment=True)

if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
