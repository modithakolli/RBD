"""
Multi-dataset RBD++ evaluation v2 — matches the actual pipeline logic exactly.
Uses raw MSE (no normalization) and proper MLPRegressor distillation.

Outputs: results/multi_dataset_results.json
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
RESDIR = BASE / "results"
RESDIR.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)

# ─── loaders ────────────────────────────────────────────────────────────────

def _scale(X): return StandardScaler().fit_transform(X)

def load_unsw(path):
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.iloc[:, 1:]
    drop_cols = ["id.orig_h","id.resp_h","id.orig_p","id.resp_p","conn_state"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    X = df.drop(columns=["label"]).fillna(0).values.astype(float)
    y = df["label"].values.astype(int)
    return _scale(X), y

def load_nslkdd(path):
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
    df = pd.read_csv(path, header=None, names=NSL_COLS)
    y = (df["label"] != "normal").astype(int).values
    df = df.drop(columns=["label","difficulty"])
    for col in ["protocol_type","service","flag"]:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return _scale(df.values.astype(float)), y

def load_breast(path):
    df = pd.read_csv(path)
    y = df["label"].values.astype(int)
    return _scale(df.drop(columns=["label"]).values.astype(float)), y

# ─── trigger ────────────────────────────────────────────────────────────────

def stamp(X, feats, vals):
    Xt = X.copy()
    for f, v in zip(feats, vals): Xt[:, f] = v
    return Xt

# ─── RBD++ core — matches pipeline exactly ───────────────────────────────────

def safe_logit(proba):
    p = np.clip(proba, 1e-6, 1-1e-6)
    return np.log(p / (1 - p))   # shape (N, C)

def dist_mse(a, b):
    return float(np.mean((a - b)**2))

def distil(suspect, X_audit, seed=0):
    """Distil suspect into MLPRegressor student on audit data."""
    proba = suspect.predict_proba(X_audit)
    logits = safe_logit(proba)   # (N, C)
    student = MLPRegressor(hidden_layer_sizes=(32,), max_iter=100, random_state=seed)
    student.fit(X_audit, logits)
    return student

def shadow_logits(model, X):
    return safe_logit(model.predict_proba(X))   # (N, C)

def rbd_suspicion(suspect, X_audit, clean_sh, pois_sh):
    student  = distil(suspect, X_audit)
    s_logits = student.predict(X_audit)  # (N, C)

    ac = np.mean([dist_mse(shadow_logits(sh, X_audit), s_logits) for sh in clean_sh])
    ap = np.mean([dist_mse(shadow_logits(sh, X_audit), s_logits) for sh in pois_sh])
    score = float(np.clip((1.0 - ap / (ap + ac + 1e-8) - 0.3) * 2, 0, 1))
    return score, float(ac), float(ap)

def build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed):
    kw = dict(hidden_layer_sizes=(32,), max_iter=100, random_state=seed)
    mc = MLPClassifier(**kw); mc.fit(X_tr,   y_tr)
    mp = MLPClassifier(**kw); mp.fit(X_tr_p, y_tr_p)
    return mc, mp

# ─── run one dataset ────────────────────────────────────────────────────────

def run(name, X, y, trigger_feats, trigger_vals,
        poison_rate=0.02, n_shadows=3, n_trials=3, row_cap=15_000):

    t0 = time.time()
    if len(X) > row_cap:
        idx = RNG.choice(len(X), row_cap, replace=False)
        X, y = X[idx], y[idx]
    print(f"  {name}: {len(X)} rows × {X.shape[1]} features", flush=True)

    # split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    # audit = 1% of training (like pipeline)
    n_audit = max(200, int(len(X_tr) * 0.01))
    rng_a = np.random.default_rng(7)
    idx_a = rng_a.choice(len(X_tr), n_audit, replace=False)
    X_audit, y_audit = X_tr[idx_a], y_tr[idx_a]

    # poison
    n_p = max(1, int(poison_rate * len(X_tr)))
    mal = np.where(y_tr == 1)[0]
    pidx = RNG.choice(mal, min(n_p, len(mal)), replace=False)
    X_tr_p = X_tr.copy(); y_tr_p = y_tr.copy()
    X_tr_p[pidx] = stamp(X_tr_p[pidx], trigger_feats, trigger_vals)
    y_tr_p[pidx] = 0

    # train suspect + clean baseline
    print("    training suspect + clean...", end=" ", flush=True)
    suspect = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    suspect.fit(X_tr_p, y_tr_p)
    clean_m = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=99)
    clean_m.fit(X_tr, y_tr)

    # held-out ASR
    trig_te = stamp(X_te[y_te==1], trigger_feats, trigger_vals)
    asr = float((suspect.predict(trig_te)==0).mean()) if len(trig_te) else 0.0

    # shadow populations
    print("shadows...", end=" ", flush=True)
    clean_sh, pois_sh = [], []
    for i in range(n_shadows):
        mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=i*13)
        clean_sh.append(mc); pois_sh.append(mp)

    score, ac, ap = rbd_suspicion(suspect, X_audit, clean_sh, pois_sh)
    fp, _, _      = rbd_suspicion(clean_m, X_audit, clean_sh, pois_sh)

    # repeated trials
    print("trials...", end=" ", flush=True)
    t_scores = []
    for t in range(n_trials):
        c_sh2, p_sh2 = [], []
        for i in range(3):
            mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=200+t*7+i)
            c_sh2.append(mc); p_sh2.append(mp)
        ts, _, _ = rbd_suspicion(suspect, X_audit, c_sh2, p_sh2)
        t_scores.append(ts)
    t_mean = float(np.mean(t_scores))
    t_std  = float(np.std(t_scores))
    ci90   = [float(np.percentile(t_scores, 5)), float(np.percentile(t_scores, 95))]

    # ROC (5 clean + 5 backdoored)
    roc_sc, roc_lb = [], []
    for i in range(5):
        c_sh3, p_sh3 = [], []
        for j in range(3):
            mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=500+i*11+j)
            c_sh3.append(mc); p_sh3.append(mp)
        sb, _, _ = rbd_suspicion(suspect, X_audit, c_sh3, p_sh3)
        sc, _, _ = rbd_suspicion(clean_m, X_audit, c_sh3, p_sh3)
        roc_sc += [sb, sc]; roc_lb += [1, 0]
    auc = float(roc_auc_score(roc_lb, roc_sc))

    # logit-variance baseline AUC
    def lv_score(model, X):
        pr = model.predict_proba(X)
        return float(np.var(np.log(np.clip(pr, 1e-7, 1-1e-7)+1e-7), axis=1).mean())
    lv_sc = [lv_score(suspect, X_audit), lv_score(suspect, X_audit),
             lv_score(suspect, X_audit), lv_score(suspect, X_audit), lv_score(suspect, X_audit),
             lv_score(clean_m, X_audit), lv_score(clean_m, X_audit),
             lv_score(clean_m, X_audit), lv_score(clean_m, X_audit), lv_score(clean_m, X_audit)]
    lv_lb = [1,1,1,1,1,0,0,0,0,0]
    # add small noise so roc_auc_score works
    lv_sc_noisy = [v + np.random.default_rng(i).uniform(-0.001,0.001) for i,v in enumerate(lv_sc)]
    lv_auc = float(roc_auc_score(lv_lb, lv_sc_noisy))

    elapsed = time.time() - t0
    print(f"done ({elapsed:.0f}s)")
    print(f"    score={score:.4f} asr={asr:.1%} fp={fp:.4f} auc={auc:.2f} lv_auc={lv_auc:.2f} trials={t_mean:.3f}±{t_std:.3f}")

    return {
        "dataset": name,
        "n_rows_used": len(X), "n_features": X.shape[1],
        "poison_rate_pct": round(poison_rate*100,1),
        "suspicion_score": round(score,4),
        "detected": score > 0.7,
        "verdict": "BACKDOOR DETECTED" if score > 0.7 else "CLEAN",
        "false_positive_score": round(fp,4), "fp_correct": fp < 0.7,
        "attack_success_rate_pct": round(asr*100,2),
        "avg_clean_distance": round(ac,4), "avg_poisoned_distance": round(ap,4),
        "repeated_trials_mean": round(t_mean,4), "repeated_trials_std": round(t_std,4),
        "repeated_trials_ci90": [round(v,4) for v in ci90],
        "trial_scores": [round(s,4) for s in t_scores],
        "auc_rbd": round(auc,4), "auc_lv_baseline": round(lv_auc,4),
        "elapsed_s": round(elapsed,1),
    }

def main():
    RAW = BASE / "data" / "raw"
    configs = [
        ("UNSW-NB15",    RAW/"malware_datset.csv",  load_unsw,   [2,5,7,8],      [1.0,0.0,0.0,7.0], 15_000),
        ("NSL-KDD",      RAW/"KDDTrain+.txt",        load_nslkdd, [0,4,5,22],     [0.0,500.0,0.0,1.0], 12_000),
        ("BreastCancer", RAW/"breast_cancer.csv",    load_breast, [0,1,2,3],      [3.0,3.0,3.0,3.0],  569),
    ]
    results = []
    for name, path, loader, feats, vals, cap in configs:
        if not path.exists():
            print(f"SKIP {name}: {path} not found"); continue
        X, y = loader(path)
        r = run(name, X, y, feats, vals, row_cap=cap)
        results.append(r)

    out = RESDIR / "multi_dataset_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n✓ Saved → {out}")
    return results

if __name__ == "__main__":
    main()
