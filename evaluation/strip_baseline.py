"""
STRIP baseline implementation for backdoor detection.
STRIP (STRong Intentional Perturbation) — Gao et al. 2019
Superimposes random clean samples onto test inputs; a backdoored model
shows anomalously low entropy on triggered inputs vs clean ones.

Runs on UNSW-NB15 and NSL-KDD.
Outputs: results/strip_comparison.json
"""
import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

BASE   = Path(__file__).parent.parent
RESDIR = BASE / "results"; RESDIR.mkdir(exist_ok=True)
RAW    = BASE / "data" / "raw"

# ─── loaders ──────────────────────────────────────────────────────────────────
def load_unsw(path):
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed"): df = df.iloc[:, 1:]
    drop = ["id.orig_h","id.resp_h","id.orig_p","id.resp_p","conn_state"]
    df   = df.drop(columns=[c for c in drop if c in df.columns])
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    X = df.drop(columns=["label"]).fillna(0).values.astype(float)
    y = df["label"].values.astype(int)
    return StandardScaler().fit_transform(X), y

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
    return StandardScaler().fit_transform(df.values.astype(float)), y

# ─── STRIP implementation ─────────────────────────────────────────────────────
def entropy(proba):
    """Shannon entropy of probability vector."""
    p = np.clip(proba, 1e-9, 1.0)
    return -np.sum(p * np.log(p), axis=1)

def strip_entropy(model, x_query, X_holdout, n_perturb=100, rng=None):
    """
    For a single query x, superimpose n_perturb random clean samples,
    return mean entropy across perturbed inputs.
    Low entropy = anomalous = backdoor signal.
    """
    if rng is None: rng = np.random.default_rng(0)
    idx  = rng.choice(len(X_holdout), n_perturb, replace=False)
    perturbed = 0.5 * x_query + 0.5 * X_holdout[idx]   # linear blend
    proba = model.predict_proba(perturbed)
    return float(entropy(proba).mean())

def run_strip(name, X, y, trigger_feats, trigger_vals,
              poison_rate=0.02, n_perturb=100, row_cap=15_000):
    rng = np.random.default_rng(42)
    if len(X) > row_cap:
        idx = rng.choice(len(X), row_cap, replace=False)
        X, y = X[idx], y[idx]
    print(f"\n[STRIP/{name}] {len(X)} rows", flush=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # poison
    n_p  = max(1, int(poison_rate * len(X_tr)))
    mal  = np.where(y_tr == 1)[0]
    pidx = rng.choice(mal, min(n_p, len(mal)), replace=False)
    X_tr_p = X_tr.copy(); y_tr_p = y_tr.copy()
    for f, v in zip(trigger_feats, trigger_vals): X_tr_p[pidx, f] = v
    y_tr_p[pidx] = 0

    suspect = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    suspect.fit(X_tr_p, y_tr_p)
    clean_m = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=99)
    clean_m.fit(X_tr, y_tr)

    # STRIP entropy on 200 test samples (100 clean + 100 triggered)
    clean_idx = rng.choice(np.where(y_te == 0)[0], min(100, (y_te==0).sum()), replace=False)
    trig_idx  = rng.choice(np.where(y_te == 1)[0], min(100, (y_te==1).sum()), replace=False)
    X_trig = X_te[trig_idx].copy()
    for f, v in zip(trigger_feats, trigger_vals): X_trig[:, f] = v

    holdout_rng = np.random.default_rng(7)
    # STRIP on suspect model
    ent_clean = [strip_entropy(suspect, X_te[i], X_tr, n_perturb, holdout_rng)
                 for i in clean_idx]
    ent_trig  = [strip_entropy(suspect, X_trig[i], X_tr, n_perturb, holdout_rng)
                 for i in range(len(X_trig))]

    # STRIP threshold = mean - 2*std of clean entropy
    threshold = np.mean(ent_clean) - 2 * np.std(ent_clean)
    detected_trig  = sum(e < threshold for e in ent_trig)
    detected_clean = sum(e < threshold for e in ent_clean)
    strip_tpr = detected_trig / len(ent_trig) if ent_trig else 0.0
    strip_fpr = detected_clean / len(ent_clean) if ent_clean else 0.0

    # STRIP AUC (entropy as anomaly score — lower = more suspicious)
    scores = [-e for e in ent_trig] + [-e for e in ent_clean]
    labels = [1]*len(ent_trig) + [0]*len(ent_clean)
    try:
        strip_auc = float(roc_auc_score(labels, scores))
    except Exception:
        strip_auc = 0.5

    # Also compute RBD++ score for comparison (quick version)
    from multi_dataset_v2 import rbd_suspicion, build_shadow_pair, safe_logit
    c_sh, p_sh = [], []
    for i in range(3):
        mc, mp = build_shadow_pair(X_tr, y_tr, X_tr_p, y_tr_p, seed=i*13)
        c_sh.append(mc); p_sh.append(mp)
    n_audit = max(200, int(len(X_tr)*0.01))
    X_audit = X_tr[rng.choice(len(X_tr), n_audit, replace=False)]
    rbd_sc, _, _ = rbd_suspicion(suspect, X_audit, c_sh, p_sh)
    rbd_fp, _, _ = rbd_suspicion(clean_m, X_audit, c_sh, p_sh)

    print(f"  STRIP AUC={strip_auc:.3f} TPR={strip_tpr:.2f} FPR={strip_fpr:.2f}")
    print(f"  RBD++ score={rbd_sc:.4f} fp={rbd_fp:.4f}")

    return {
        "dataset": name,
        "strip_auc": round(strip_auc, 4),
        "strip_tpr": round(strip_tpr, 4),
        "strip_fpr": round(strip_fpr, 4),
        "strip_threshold": round(threshold, 4),
        "mean_clean_entropy": round(np.mean(ent_clean), 4),
        "mean_trig_entropy": round(np.mean(ent_trig), 4),
        "rbd_score": round(rbd_sc, 4),
        "rbd_fp": round(rbd_fp, 4),
        "rbd_detected": rbd_sc > 0.7,
    }

def main():
    import sys
    sys.path.insert(0, str(BASE / "evaluation"))

    configs = [
        ("UNSW-NB15",    RAW/"malware_datset.csv",  load_unsw,
         [2,5,7,8], [1.0,0.0,0.0,7.0], 15_000),
        ("NSL-KDD",      RAW/"KDDTrain+.txt",        load_nslkdd,
         [0,4,5,22], [0.0,500.0,0.0,1.0], 12_000),
    ]
    results = []
    for name, path, loader, feats, vals, cap in configs:
        if not path.exists():
            print(f"SKIP {name}"); continue
        X, y = loader(path)
        r = run_strip(name, X, y, feats, vals, row_cap=cap)
        results.append(r)

    out = RESDIR / "strip_comparison.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n✓ Saved → {out}")

    print("\n═══ STRIP vs RBD++ Comparison ═══")
    for r in results:
        print(f"{r['dataset']}: STRIP AUC={r['strip_auc']}  "
              f"RBD++ score={r['rbd_score']} detected={r['rbd_detected']}")

if __name__ == "__main__":
    main()
