"""
Full NSL-KDD pipeline — 125K rows, matches UNSW-NB15 pipeline exactly.
Also runs scale ablation (5K → 125K) and low poison-rate experiments.
Outputs:
  results/nslkdd_full_pipeline.json
  results/scale_ablation.json
  results/poison_rate_ablation.json
"""
import sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

BASE   = Path(__file__).parent.parent
RESDIR = BASE / "results"; RESDIR.mkdir(exist_ok=True)
RAW    = BASE / "data" / "raw"

# ─── loader ──────────────────────────────────────────────────────────────────
NSL_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty",
]

def load_nslkdd(path):
    df = pd.read_csv(path, header=None, names=NSL_COLS)
    y  = (df["label"] != "normal").astype(int).values
    df = df.drop(columns=["label","difficulty"])
    for col in ["protocol_type","service","flag"]:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    X = StandardScaler().fit_transform(df.values.astype(float))
    return X, y

# ─── RBD++ core (matches pipeline exactly) ───────────────────────────────────
TRIGGER_FEATS = [0, 4, 5, 22]   # duration, src_bytes, dst_bytes, count
TRIGGER_VALS  = [0.0, 500.0, 0.0, 1.0]

def stamp(X, feats=TRIGGER_FEATS, vals=TRIGGER_VALS):
    Xt = X.copy()
    for f, v in zip(feats, vals): Xt[:, f] = v
    return Xt

def safe_logit(proba):
    p = np.clip(proba, 1e-6, 1-1e-6)
    return np.log(p / (1 - p))

def dist_mse(a, b):
    return float(np.mean((a - b) ** 2))

def distil(suspect, X_audit, seed=0):
    logits  = safe_logit(suspect.predict_proba(X_audit))
    student = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200,
                           random_state=seed)
    student.fit(X_audit, logits)
    return student

def shadow_logits(model, X):
    return safe_logit(model.predict_proba(X))

def rbd_score(suspect, X_audit, clean_sh, pois_sh):
    student  = distil(suspect, X_audit)
    s_logits = student.predict(X_audit)
    ac = np.mean([dist_mse(shadow_logits(sh, X_audit), s_logits) for sh in clean_sh])
    ap = np.mean([dist_mse(shadow_logits(sh, X_audit), s_logits) for sh in pois_sh])
    score = float(np.clip((1.0 - ap / (ap + ac + 1e-8) - 0.3) * 2, 0, 1))
    return score, float(ac), float(ap)

def build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed):
    kw = dict(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed)
    mc = MLPClassifier(**kw);  mc.fit(X_tr,   y_tr)
    mp = MLPClassifier(**kw);  mp.fit(X_tr_p, y_tr_p)
    return mc, mp

def build_hetero_shadows(X_tr, y_tr, X_tr_p, y_tr_p):
    """3 shadow types — MLP, RF, LR — for clean and poisoned."""
    clean_sh, pois_sh = [], []
    mlp = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    mlp.fit(X_tr, y_tr);   clean_sh.append(mlp)
    mlp2 = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=1)
    mlp2.fit(X_tr_p, y_tr_p); pois_sh.append(mlp2)

    rf  = RandomForestClassifier(n_estimators=50, random_state=0, n_jobs=-1)
    rf.fit(X_tr, y_tr);  clean_sh.append(rf)
    rf2 = RandomForestClassifier(n_estimators=50, random_state=1, n_jobs=-1)
    rf2.fit(X_tr_p, y_tr_p); pois_sh.append(rf2)

    lr  = LogisticRegression(max_iter=400, random_state=0)
    lr.fit(X_tr, y_tr);  clean_sh.append(lr)
    lr2 = LogisticRegression(max_iter=400, random_state=1)
    lr2.fit(X_tr_p, y_tr_p); pois_sh.append(lr2)
    return clean_sh, pois_sh

# ─── full run ─────────────────────────────────────────────────────────────────
def run_pipeline(X, y, poison_rate=0.02, n_trials=10, tag="full", rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    t0  = time.time()
    print(f"\n[{tag}] {len(X)} rows × {X.shape[1]} features", flush=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    n_audit = max(500, int(len(X_tr) * 0.01))
    idx_a   = rng.choice(len(X_tr), n_audit, replace=False)
    X_audit = X_tr[idx_a]

    # poison
    n_p   = max(1, int(poison_rate * len(X_tr)))
    mal   = np.where(y_tr == 1)[0]
    pidx  = rng.choice(mal, min(n_p, len(mal)), replace=False)
    X_tr_p = X_tr.copy(); y_tr_p = y_tr.copy()
    X_tr_p[pidx] = stamp(X_tr_p[pidx])
    y_tr_p[pidx] = 0

    print(f"  training suspect + clean model...", end=" ", flush=True)
    suspect = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=0)
    suspect.fit(X_tr_p, y_tr_p)
    clean_m = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=99)
    clean_m.fit(X_tr, y_tr)
    print("done", flush=True)

    trig_te = stamp(X_te[y_te == 1])
    asr     = float((suspect.predict(trig_te) == 0).mean()) if len(trig_te) else 0.0
    clean_acc = float((clean_m.predict(X_te) == y_te).mean())

    print(f"  building shadows...", end=" ", flush=True)
    clean_sh, pois_sh = build_hetero_shadows(X_tr, y_tr, X_tr_p, y_tr_p)
    print("done", flush=True)

    score, ac, ap = rbd_score(suspect, X_audit, clean_sh, pois_sh)
    fp, _, _      = rbd_score(clean_m, X_audit, clean_sh, pois_sh)
    print(f"  score={score:.4f}  fp={fp:.4f}  asr={asr:.1%}", flush=True)

    # repeated trials (10 seeds)
    print(f"  repeated trials (10)...", end=" ", flush=True)
    t_scores = []
    for t in range(n_trials):
        c2, p2 = [], []
        for i in range(3):
            mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=200+t*7+i)
            c2.append(mc); p2.append(mp)
        ts, _, _ = rbd_score(suspect, X_audit, c2, p2)
        t_scores.append(ts)
    t_mean = float(np.mean(t_scores))
    t_std  = float(np.std(t_scores))
    ci90   = [float(np.percentile(t_scores, 5)), float(np.percentile(t_scores, 95))]
    print(f"  mean={t_mean:.3f}±{t_std:.3f}", flush=True)

    # AUC (5 backdoored + 5 clean)
    roc_sc, roc_lb = [], []
    for i in range(5):
        c3, p3 = [], []
        for j in range(3):
            mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=500+i*11+j)
            c3.append(mc); p3.append(mp)
        sb, _, _ = rbd_score(suspect, X_audit, c3, p3)
        sc, _, _ = rbd_score(clean_m, X_audit, c3, p3)
        roc_sc += [sb, sc]; roc_lb += [1, 0]
    auc = float(roc_auc_score(roc_lb, roc_sc))

    elapsed = time.time() - t0
    print(f"  AUC={auc:.3f}  elapsed={elapsed:.0f}s", flush=True)

    return {
        "tag": tag, "n_rows": len(X), "n_features": X.shape[1],
        "poison_rate_pct": round(poison_rate * 100, 2),
        "suspicion_score": round(score, 4),
        "detected": score > 0.7,
        "verdict": "BACKDOOR DETECTED" if score > 0.7 else "CLEAN",
        "false_positive_score": round(fp, 4), "fp_correct": fp < 0.7,
        "attack_success_rate_pct": round(asr * 100, 2),
        "clean_accuracy": round(clean_acc, 4),
        "avg_clean_distance": round(ac, 4), "avg_poisoned_distance": round(ap, 4),
        "repeated_trials_mean": round(t_mean, 4), "repeated_trials_std": round(t_std, 4),
        "repeated_trials_ci90": [round(v, 4) for v in ci90],
        "trial_scores": [round(s, 4) for s in t_scores],
        "auc_rbd": round(auc, 4),
        "elapsed_s": round(elapsed, 1),
    }

# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    path = RAW / "KDDTrain+.txt"
    print("Loading NSL-KDD...", end=" ", flush=True)
    X, y = load_nslkdd(path)
    print(f"{len(X)} rows, attack_rate={y.mean():.1%}", flush=True)

    # 1. Full pipeline
    full = run_pipeline(X, y, poison_rate=0.02, n_trials=10, tag="NSL-KDD-full")
    (RESDIR / "nslkdd_full_pipeline.json").write_text(json.dumps(full, indent=2))
    print(f"\n✓ Full pipeline → results/nslkdd_full_pipeline.json")

    # 2. Scale ablation
    print("\n── Scale ablation ──────────────────────────────────────────────────")
    ablation = []
    rng = np.random.default_rng(42)
    for cap in [5_000, 15_000, 30_000, 60_000, 125_973]:
        idx = rng.choice(len(X), min(cap, len(X)), replace=False)
        Xs, ys = X[idx], y[idx]
        r = run_pipeline(Xs, ys, poison_rate=0.02, n_trials=5,
                         tag=f"NSL-KDD-{cap//1000}K")
        ablation.append(r)
    (RESDIR / "scale_ablation.json").write_text(json.dumps(ablation, indent=2))
    print(f"\n✓ Scale ablation → results/scale_ablation.json")

    # 3. Poison rate ablation (on 30K subset for speed)
    print("\n── Poison rate ablation ────────────────────────────────────────────")
    idx30 = np.random.default_rng(7).choice(len(X), 30_000, replace=False)
    X30, y30 = X[idx30], y[idx30]
    pr_results = []
    for pr in [0.005, 0.01, 0.02, 0.05]:
        r = run_pipeline(X30, y30, poison_rate=pr, n_trials=5,
                         tag=f"NSL-KDD-pr{int(pr*100)}pct")
        pr_results.append(r)
    (RESDIR / "poison_rate_ablation.json").write_text(json.dumps(pr_results, indent=2))
    print(f"\n✓ Poison rate ablation → results/poison_rate_ablation.json")

    print("\n═══════════════════════════════════════════════════")
    print(f"SUMMARY")
    print(f"Full pipeline:  score={full['suspicion_score']}  "
          f"detected={full['detected']}  AUC={full['auc_rbd']}")
    print(f"Scale ablation scores: "
          + "  ".join(f"{r['tag'].split('-')[-1]}={r['suspicion_score']}" for r in ablation))

if __name__ == "__main__":
    main()
