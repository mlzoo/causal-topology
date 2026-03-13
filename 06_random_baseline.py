import json, pickle, numpy as np
from pathlib import Path
from ripser import ripser
from persim import wasserstein as wdist
from scipy.stats import spearmanr

ARTIFACTS = Path("/data/research-v2/mayuanai/pilot/artifacts")
OUTPUT = Path("/data/research-v2/mayuanai/pilot/new_experiments")
STRATA = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]

with open(ARTIFACTS / "embeddings.pkl", "rb") as f:
    embs = pickle.load(f)

def persistence_entropy(dgm):
    lt = dgm[:, 1] - dgm[:, 0]
    lt = lt[np.isfinite(lt) & (lt > 0)]
    if len(lt) == 0: return 0.0
    p = lt / lt.sum()
    return -np.sum(p * np.log(p + 1e-12))

N_SUB = 500  # subsample size for speed
dim = 256

# Observed entropies at n=500
print("Observed entropies (n=500):", flush=True)
obs = {}
for pk in STRATA:
    X = embs[pk]
    ents = []
    for _ in range(10):
        idx = np.random.choice(X.shape[0], N_SUB, replace=False)
        dgms = ripser(X[idx], maxdim=1, thresh=2.0)["dgms"]
        ents.append(persistence_entropy(dgms[1]))
    obs[pk] = np.mean(ents)
    print(f"  {pk}: {obs[pk]:.4f}", flush=True)

obs_range = max(obs.values()) - min(obs.values())
print(f"Observed range: {obs_range:.4f}", flush=True)

# Random baseline: 5 random point clouds, 30 trials
print("\nRandom baseline (30 trials of 5 random clouds, n=500, d=256):", flush=True)
null_ranges = []
for t in range(30):
    trial_ents = []
    for _ in range(5):
        X_rand = np.random.randn(N_SUB, dim).astype(np.float32)
        # Match observed distance scale
        norms = np.linalg.norm(X_rand, axis=1, keepdims=True)
        X_rand = X_rand / norms * 0.635
        dgms = ripser(X_rand, maxdim=1, thresh=2.0)["dgms"]
        trial_ents.append(persistence_entropy(dgms[1]))
    null_ranges.append(max(trial_ents) - min(trial_ents))
    print(f"  Trial {t+1}/30: range={null_ranges[-1]:.4f}", flush=True)

null_mean = np.mean(null_ranges)
null_std = np.std(null_ranges)
p_val = np.mean(np.array(null_ranges) >= obs_range)
print(f"\nNull range: {null_mean:.4f} ± {null_std:.4f}", flush=True)
print(f"Observed range: {obs_range:.4f}", flush=True)
print(f"P(null >= observed): {p_val:.4f}", flush=True)
print(f"Observed/Null ratio: {obs_range/null_mean:.2f}x", flush=True)

# Wasserstein distances
print("\nWasserstein distances:", flush=True)
dgms_cache = {}
for pk in STRATA:
    X = embs[pk]
    idx = np.random.choice(X.shape[0], N_SUB, replace=False)
    dgms_cache[pk] = ripser(X[idx], maxdim=1, thresh=2.0)["dgms"]

for i, ki in enumerate(STRATA):
    for j, kj in enumerate(STRATA):
        if i < j:
            d = wdist(dgms_cache[ki][1], dgms_cache[kj][1])
            print(f"  {ki[:8]} vs {kj[:8]}: {d:.4f}", flush=True)

results = {
    "observed_range": float(obs_range),
    "null_range_mean": float(null_mean), "null_range_std": float(null_std),
    "p_range": float(p_val), "ratio": float(obs_range/null_mean),
}
(OUTPUT / "baseline_fast.json").write_text(json.dumps(results, indent=2))
print("Done!", flush=True)
