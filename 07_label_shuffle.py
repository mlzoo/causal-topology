"""
Label shuffle control experiment:
If we randomly assign economic labels to the SAME point clouds,
does the monotonic trend persist? If yes → LLM bias, not economic status.
"""
import json, pickle, numpy as np
from pathlib import Path
from ripser import ripser
from scipy.stats import spearmanr
from itertools import permutations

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

min_n = min(embs[k].shape[0] for k in STRATA)

# Step 1: Compute true entropies (equal-size, 20 repeats for speed)
print("=== TRUE ENTROPIES ===", flush=True)
true_ents = {}
for pk in STRATA:
    X = embs[pk]
    vals = []
    for _ in range(20):
        idx = np.random.choice(X.shape[0], min_n, replace=False)
        dgms = ripser(X[idx], maxdim=1, thresh=2.0)["dgms"]
        vals.append(persistence_entropy(dgms[1]))
    true_ents[pk] = np.mean(vals)
    print(f"  {pk}: {true_ents[pk]:.4f}", flush=True)

true_values = [true_ents[k] for k in STRATA]
true_rho, _ = spearmanr(range(5), true_values)
print(f"True rho: {true_rho:.4f}", flush=True)

# Step 2: Label shuffle — pool ALL claims, randomly split into 5 equal groups
print("\n=== LABEL SHUFFLE CONTROL ===", flush=True)
all_X = np.vstack([embs[k] for k in STRATA])
print(f"Total points: {all_X.shape[0]}", flush=True)

N_SHUFFLES = 50
shuffle_rhos = []
for s in range(N_SHUFFLES):
    np.random.shuffle(all_X)
    # Split into 5 equal groups
    chunk = min_n
    shuffled_ents = []
    for i in range(5):
        X_chunk = all_X[i*chunk:(i+1)*chunk]
        dgms = ripser(X_chunk, maxdim=1, thresh=2.0)["dgms"]
        shuffled_ents.append(persistence_entropy(dgms[1]))
    rho, _ = spearmanr(range(5), shuffled_ents)
    shuffle_rhos.append(rho)
    print(f"  Shuffle {s+1}/{N_SHUFFLES}: rho={rho:.4f}, ents={[f'{e:.4f}' for e in shuffled_ents]}", flush=True)

shuffle_rhos = np.array(shuffle_rhos)
p_shuffle = np.mean(shuffle_rhos >= true_rho)
print(f"\nShuffle results:", flush=True)
print(f"  Mean shuffle rho: {np.mean(shuffle_rhos):.4f} ± {np.std(shuffle_rhos):.4f}", flush=True)
print(f"  True rho: {true_rho:.4f}", flush=True)
print(f"  P(shuffle rho >= true rho): {p_shuffle:.4f}", flush=True)
print(f"  Max shuffle rho: {np.max(shuffle_rhos):.4f}", flush=True)

# Step 3: Also test — keep point clouds intact but shuffle labels
print("\n=== LABEL PERMUTATION (keep clouds, shuffle assignments) ===", flush=True)
# This tests: if we assign Factory's cloud the label "Hedge Fund" etc,
# does the monotonic trend hold? It shouldn't if the trend is real.
all_perms = list(permutations(range(5)))
perm_rhos = []
for perm in all_perms:
    permuted = [true_values[i] for i in perm]
    rho, _ = spearmanr(range(5), permuted)
    perm_rhos.append(rho)
n_geq = sum(1 for r in perm_rhos if r >= true_rho)
print(f"  Permutations with rho >= {true_rho:.4f}: {n_geq}/120", flush=True)
print(f"  Permutation p: {n_geq/120:.4f}", flush=True)

results = {
    "true_rho": float(true_rho),
    "true_entropies": {k: float(v) for k, v in true_ents.items()},
    "shuffle_control": {
        "n_shuffles": N_SHUFFLES,
        "mean_rho": float(np.mean(shuffle_rhos)),
        "std_rho": float(np.std(shuffle_rhos)),
        "max_rho": float(np.max(shuffle_rhos)),
        "p_value": float(p_shuffle),
    },
    "label_permutation": {
        "n_geq": n_geq, "p_value": float(n_geq/120),
    },
}
(OUTPUT / "label_shuffle.json").write_text(json.dumps(results, indent=2))
print(f"\nSaved to {OUTPUT / 'label_shuffle.json'}", flush=True)
print("Done!", flush=True)
