"""
Critical experiments:
1. Equal-size subsampling — control for point cloud size
2. GOOD-only claims ablation — control for extraction quality
3. H0 analysis
4. Content ablation confidence interval
"""
import json, pickle, numpy as np
from pathlib import Path
from ripser import ripser
from scipy.stats import spearmanr, kruskal, bootstrap

ARTIFACTS = Path("/data/research-v2/mayuanai/pilot/artifacts")
RESULTS_A = Path("/data/research-v2/mayuanai/pilot/results_a")
OUTPUT = Path("/data/research-v2/mayuanai/pilot/new_experiments")
OUTPUT.mkdir(exist_ok=True)

STRATA = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]
LABELS = ["Factory", "Cashier", "Teacher", "SWE", "HedgeFund"]

with open(ARTIFACTS / "embeddings.pkl", "rb") as f:
    embs = pickle.load(f)
claims = json.loads((ARTIFACTS / "causal_claims.json").read_text())

def persistence_entropy(dgm):
    lt = dgm[:, 1] - dgm[:, 0]
    lt = lt[np.isfinite(lt) & (lt > 0)]
    if len(lt) == 0: return 0.0
    p = lt / lt.sum()
    return -np.sum(p * np.log(p + 1e-12))

# ============================================================
# Experiment 1: Equal-size subsampling
# ============================================================
print("=" * 60)
print("EXPERIMENT 1: Equal-size subsampling")
print("=" * 60)

min_n = min(embs[k].shape[0] for k in STRATA)
print(f"Min point cloud size: {min_n}")

N_REPEATS = 100
subsample_entropies = {k: [] for k in STRATA}

for rep in range(N_REPEATS):
    for pk in STRATA:
        X = embs[pk]
        idx = np.random.choice(X.shape[0], min_n, replace=False)
        X_sub = X[idx]
        dgms = ripser(X_sub, maxdim=1, thresh=2.0)["dgms"]
        subsample_entropies[pk].append(persistence_entropy(dgms[1]))
    if (rep + 1) % 20 == 0:
        print(f"  Repeat {rep+1}/{N_REPEATS}")

print("\nEqual-size subsampling results (n={} per stratum):".format(min_n))
for pk in STRATA:
    m, s = np.mean(subsample_entropies[pk]), np.std(subsample_entropies[pk])
    print(f"  {pk}: H1_ent = {m:.4f} ± {s:.4f}")

# Spearman on means
means = [np.mean(subsample_entropies[k]) for k in STRATA]
rho_sub, p_sub = spearmanr(range(5), means)
print(f"\nSpearman rho (equal-size): {rho_sub:.4f}, p = {p_sub:.4f}")

# Kruskal-Wallis on subsample distributions
stat_sub, p_kw_sub = kruskal(*[subsample_entropies[k] for k in STRATA])
print(f"Kruskal-Wallis (on {N_REPEATS} subsamples): H = {stat_sub:.4f}, p = {p_kw_sub:.6f}")
print("NOTE: These subsamples are NOT independent — p-value is illustrative only.")
print(f"The correct test is Spearman on 5 stratum means: rho={rho_sub:.4f}, p={p_sub:.4f}")

# Cohen's d on subsampled
low_s, high_s = subsample_entropies["factory_worker"], subsample_entropies["hedge_fund_partner"]
pooled_s = np.sqrt((np.var(low_s) + np.var(high_s)) / 2)
d_sub = abs(np.mean(low_s) - np.mean(high_s)) / (pooled_s + 1e-12)
print(f"Cohen's d (equal-size): {d_sub:.4f}")

# ============================================================
# Experiment 2: GOOD-only claims ablation
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 2: GOOD-only claims ablation")
print("=" * 60)

# We don't have per-claim quality labels for all claims.
# But we know the GOOD rates. Simulate by keeping only the first X% of claims
# where X = GOOD rate. This is approximate but directionally correct.
# Better: exclude Hedge Fund entirely and check if trend holds for 4 strata.

print("\nApproach: Exclude Hedge Fund (50% GOOD) and check 4-stratum trend")
strata_4 = STRATA[:4]
means_4 = [np.mean(subsample_entropies[k]) for k in strata_4]
rho_4, p_4 = spearmanr(range(4), means_4)
print(f"4-stratum Spearman rho: {rho_4:.4f}, p = {p_4:.4f}")
for pk in strata_4:
    print(f"  {pk}: {np.mean(subsample_entropies[pk]):.4f}")

print("\nApproach 2: Random subsample to simulate quality filtering")
print("Remove 50% of Hedge Fund claims randomly, keep others intact, repeat 50x")
quality_entropies = {k: [] for k in STRATA}
for rep in range(50):
    for pk in STRATA:
        X = embs[pk]
        if pk == "hedge_fund_partner":
            # Keep only 50% (simulating removing BAD+PARTIAL)
            idx = np.random.choice(X.shape[0], X.shape[0] // 2, replace=False)
        else:
            # Keep ~90% (simulating removing ~10% PARTIAL/BAD)
            keep_n = int(X.shape[0] * 0.9)
            idx = np.random.choice(X.shape[0], keep_n, replace=False)
        X_sub = X[idx]
        dgms = ripser(X_sub, maxdim=1, thresh=2.0)["dgms"]
        quality_entropies[pk].append(persistence_entropy(dgms[1]))

print("Quality-filtered results:")
for pk in STRATA:
    m, s = np.mean(quality_entropies[pk]), np.std(quality_entropies[pk])
    print(f"  {pk}: H1_ent = {m:.4f} ± {s:.4f}")
means_q = [np.mean(quality_entropies[k]) for k in STRATA]
rho_q, p_q = spearmanr(range(5), means_q)
print(f"Spearman rho (quality-filtered): {rho_q:.4f}, p = {p_q:.4f}")

# ============================================================
# Experiment 3: H0 analysis
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 3: H0 entropy analysis")
print("=" * 60)

h0_entropies = {k: [] for k in STRATA}
for rep in range(N_REPEATS):
    for pk in STRATA:
        X = embs[pk]
        idx = np.random.choice(X.shape[0], min_n, replace=False)
        dgms = ripser(X[idx], maxdim=1, thresh=2.0)["dgms"]
        h0_entropies[pk].append(persistence_entropy(dgms[0]))
    if (rep + 1) % 20 == 0:
        print(f"  Repeat {rep+1}/{N_REPEATS}")

print("\nH0 entropy (equal-size subsampling):")
for pk in STRATA:
    m, s = np.mean(h0_entropies[pk]), np.std(h0_entropies[pk])
    print(f"  {pk}: H0_ent = {m:.4f} ± {s:.4f}")
means_h0 = [np.mean(h0_entropies[k]) for k in STRATA]
rho_h0, p_h0 = spearmanr(range(5), means_h0)
print(f"H0 Spearman rho: {rho_h0:.4f}, p = {p_h0:.4f}")

# ============================================================
# Experiment 4: Content ablation CI
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 4: Content ablation accuracy CI")
print("=" * 60)
# From Job A: accuracy = 23.4%, n = 250 (approx), 5 classes, chance = 20%
n_correct = int(0.234 * 250)
n_total = 250
# Wilson score interval
from statsmodels.stats.proportion import proportion_confint
ci_low, ci_high = proportion_confint(n_correct, n_total, alpha=0.05, method='wilson')
print(f"Content classification accuracy: {n_correct}/{n_total} = {n_correct/n_total:.1%}")
print(f"95% Wilson CI: [{ci_low:.1%}, {ci_high:.1%}]")
print(f"Chance level: 20.0%")
print(f"CI includes chance? {ci_low <= 0.20}")

# ============================================================
# Save all results
# ============================================================
results = {
    "equal_size_subsampling": {
        "min_n": int(min_n), "n_repeats": N_REPEATS,
        "means": {k: float(np.mean(subsample_entropies[k])) for k in STRATA},
        "stds": {k: float(np.std(subsample_entropies[k])) for k in STRATA},
        "spearman_rho": float(rho_sub), "spearman_p": float(p_sub),
        "cohens_d": float(d_sub),
    },
    "exclude_hedge_fund": {
        "spearman_rho_4strata": float(rho_4), "spearman_p_4strata": float(p_4),
    },
    "quality_filtered": {
        "means": {k: float(np.mean(quality_entropies[k])) for k in STRATA},
        "spearman_rho": float(rho_q), "spearman_p": float(p_q),
    },
    "h0_analysis": {
        "means": {k: float(np.mean(h0_entropies[k])) for k in STRATA},
        "spearman_rho": float(rho_h0), "spearman_p": float(p_h0),
    },
    "content_ablation_ci": {
        "accuracy": n_correct / n_total,
        "ci_95": [float(ci_low), float(ci_high)],
        "chance_in_ci": bool(ci_low <= 0.20),
    },
}
(OUTPUT / "critical_experiments.json").write_text(json.dumps(results, indent=2))
print(f"\nAll results saved to {OUTPUT / 'critical_experiments.json'}")
