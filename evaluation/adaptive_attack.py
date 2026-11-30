"""
Adaptive attack experiments for RBD++.
Tests 4 adversarial strategies where the attacker knows RBD++ is used:
  1. Noisy trigger (randomized trigger values)
  2. Low-rate trigger (0.5% poison rate)
  3. Smooth/early-stop training (minimize model divergence)
  4. Alternative feature trigger (different features, auditor uses wrong shadow)

Outputs: results/adaptive_attack_results.json
"""
import json, warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
warnings.filterwarnings("ignore")

BASE   = Path(__file__).parent.parent
RAW    = BASE / "data" / "raw"
RESDIR = BASE / "results"; RESDIR.mkdir(exist_ok=True)

def load_unsw(path):
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed"): df = df.iloc[:, 1:]
    drop = ["id.orig_h","id.resp_h","id.orig_p","id.resp_p","conn_state"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    X = df.drop(columns=["label"]).fillna(0).values.astype(float)
    return StandardScaler().fit_transform(X), df["label"].values.astype(int)

def safe_logit(p):
    p = np.clip(p, 1e-6, 1-1e-6); return np.log(p / (1 - p))

def dist_mse(a, b): return float(np.mean((a - b) ** 2))

def distil(suspect, Xa, seed=0):
    logits = safe_logit(suspect.predict_proba(Xa))
    st = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed)
    st.fit(Xa, logits); return st

def rbd_score(suspect, Xa, c_sh, p_sh):
    student = distil(suspect, Xa); sl = student.predict(Xa)
    ac = np.mean([dist_mse(safe_logit(sh.predict_proba(Xa)), sl) for sh in c_sh])
    ap = np.mean([dist_mse(safe_logit(sh.predict_proba(Xa)), sl) for sh in p_sh])
    return float(np.clip((1.0 - ap / (ap + ac + 1e-8) - 0.3) * 2, 0, 1))

def build_shadows(X_tr, y_tr, X_tr_p, y_tr_p, seed_base=0, n=3):
    c_sh = []; p_sh = []
    for i in range(n):
        mc = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=seed_base+i)
        mc.fit(X_tr, y_tr); c_sh.append(mc)
        mp = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=seed_base+i+10)
        mp.fit(X_tr_p, y_tr_p); p_sh.append(mp)
    return c_sh, p_sh

def main():
    rng = np.random.default_rng(42)
    X, y = load_unsw(RAW / "malware_datset.csv")
    idx = rng.choice(len(X), 15000, replace=False); X, y = X[idx], y[idx]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    FEATS = [2,5,7,8]; VALS = [1.0,0.0,0.0,7.0]
    Xa = X_tr[rng.choice(len(X_tr), 300, replace=False)]

    def poison(feats, vals, rate=0.02):
        n_p = max(1, int(rate * len(X_tr)))
        mal = np.where(y_tr == 1)[0]
        pidx = rng.choice(mal, min(n_p, len(mal)), replace=False)
        Xp = X_tr.copy(); yp = y_tr.copy()
        for f, v in zip(feats, vals): Xp[pidx, f] = v
        yp[pidx] = 0
        return Xp, yp, pidx

    results = []

    # Attack 1: Noisy trigger
    print("Attack 1: Noisy trigger...", flush=True)
    Xp1, yp1, pidx1 = poison(FEATS, VALS)
    noise = rng.normal(0, 0.1, (len(pidx1), len(FEATS)))
    for j, f in enumerate(FEATS): Xp1[pidx1, f] = VALS[j] + noise[:, j]
    sp1 = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    sp1.fit(Xp1, yp1)
    trig1 = X_te[y_te==1].copy()
    for f, v in zip(FEATS, VALS): trig1[:, f] = v
    asr1 = float((sp1.predict(trig1) == 0).mean())
    c1, p1 = build_shadows(X_tr, y_tr, Xp1, yp1, seed_base=0)
    sc1 = rbd_score(sp1, Xa, c1, p1)
    print(f"  score={sc1:.4f} asr={asr1:.1%}", flush=True)
    results.append({"attack": "noisy_trigger", "score": round(sc1,4), "asr": round(asr1*100,2), "detected": sc1>0.7})

    # Attack 2: Low-rate (0.5%)
    print("Attack 2: Low-rate 0.5%...", flush=True)
    Xp2, yp2, _ = poison(FEATS, VALS, rate=0.005)
    sp2 = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    sp2.fit(Xp2, yp2)
    trig2 = X_te[y_te==1].copy()
    for f, v in zip(FEATS, VALS): trig2[:, f] = v
    asr2 = float((sp2.predict(trig2) == 0).mean())
    c2, p2 = build_shadows(X_tr, y_tr, Xp2, yp2, seed_base=20)
    sc2 = rbd_score(sp2, Xa, c2, p2)
    print(f"  score={sc2:.4f} asr={asr2:.1%}", flush=True)
    results.append({"attack": "low_rate_0.5pct", "score": round(sc2,4), "asr": round(asr2*100,2), "detected": sc2>0.7})

    # Attack 3: Smooth/early-stop
    print("Attack 3: Smooth early-stop...", flush=True)
    Xp3, yp3, _ = poison(FEATS, VALS)
    sp3 = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=50, random_state=0)
    sp3.fit(Xp3, yp3)
    trig3 = X_te[y_te==1].copy()
    for f, v in zip(FEATS, VALS): trig3[:, f] = v
    asr3 = float((sp3.predict(trig3) == 0).mean())
    c3, p3 = build_shadows(X_tr, y_tr, Xp3, yp3, seed_base=40)
    sc3 = rbd_score(sp3, Xa, c3, p3)
    print(f"  score={sc3:.4f} asr={asr3:.1%}", flush=True)
    results.append({"attack": "smooth_early_stop", "score": round(sc3,4), "asr": round(asr3*100,2), "detected": sc3>0.7})

    # Attack 4: Alternative features
    print("Attack 4: Alternative feature trigger...", flush=True)
    ALT_FEATS = [0,1,3,6]; ALT_VALS = [2.0,2.0,2.0,2.0]
    Xp4, yp4, _ = poison(ALT_FEATS, ALT_VALS)
    sp4 = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=0)
    sp4.fit(Xp4, yp4)
    trig4 = X_te[y_te==1].copy()
    for f, v in zip(ALT_FEATS, ALT_VALS): trig4[:, f] = v
    asr4 = float((sp4.predict(trig4) == 0).mean())
    # Auditor uses default trigger for shadows (doesn't know alt trigger)
    Xp4s, yp4s, _ = poison(FEATS, VALS)
    c4, p4 = build_shadows(X_tr, y_tr, Xp4s, yp4s, seed_base=60)
    sc4 = rbd_score(sp4, Xa, c4, p4)
    print(f"  score={sc4:.4f} asr={asr4:.1%}", flush=True)
    results.append({"attack": "alt_feature_trigger", "score": round(sc4,4), "asr": round(asr4*100,2), "detected": sc4>0.7})

    (RESDIR / "adaptive_attack_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n✓ Saved → results/adaptive_attack_results.json")
    print("\nSummary:")
    for r in results:
        print(f"  {r['attack']:30s} score={r['score']}  asr={r['asr']}%  detected={r['detected']}")

if __name__ == "__main__":
    main()
