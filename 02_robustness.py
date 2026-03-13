"""
Job A: Robustness analyses on existing data
- Multi-threshold sensitivity
- Distance distribution analysis
- H1 significance at multiple thresholds
- Attribution classification ablation (individual vs structural)
- Extraction quality spot-check (LLM self-evaluation)
"""
import json, os, pickle, subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "/opt/ml/code/requirements.txt", "-q"])

import numpy as np
from pathlib import Path
import boto3
from botocore.config import Config
import wandb
from ripser import ripser
from persim import wasserstein as wdist
from scipy.stats import spearmanr, kruskal
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
CLAUDE_MODEL = "global.anthropic.claude-opus-4-5-20251101-v1:0"
WANDB_KEY = os.environ.get("WANDB_API_KEY", "")
OUTPUT = Path("/opt/ml/model")
OUTPUT.mkdir(exist_ok=True)
INPUT = Path("/opt/ml/input/data/training")

STRATA = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]
LABELS = ["Factory", "Cashier", "Teacher", "SWE", "HedgeFund"]
COLORS = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]

bedrock = boto3.client("bedrock-runtime", region_name=REGION,
                       config=Config(read_timeout=120, retries={"max_attempts": 5, "mode": "adaptive"}))

def load_data():
    claims = json.loads((INPUT / "causal_claims.json").read_text())
    with open(INPUT / "embeddings.pkl", "rb") as f:
        embs = pickle.load(f)
    return claims, embs

def persistence_entropy(dgm):
    lt = dgm[:, 1] - dgm[:, 0]
    lt = lt[np.isfinite(lt) & (lt > 0)]
    if len(lt) == 0: return 0.0
    p = lt / lt.sum()
    return -np.sum(p * np.log(p + 1e-12))

# ---- Task 1: Multi-threshold sensitivity ----
def multi_threshold(embs, run):
    print("\n=== MULTI-THRESHOLD SENSITIVITY ===", flush=True)
    thresholds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    results = {}
    for thresh in thresholds:
        ents = {}
        for pk in STRATA:
            X = embs[pk]
            dgms = ripser(X, maxdim=1, thresh=thresh)["dgms"]
            ents[pk] = persistence_entropy(dgms[1])
        vals = [ents[k] for k in STRATA]
        rho, p = spearmanr(range(5), vals)
        results[str(thresh)] = {"entropies": ents, "spearman_rho": float(rho), "spearman_p": float(p)}
        run.log({f"threshold/{thresh}/spearman_rho": rho})
        print(f"  thresh={thresh}: rho={rho:.4f}, p={p:.4f}", flush=True)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, pk in enumerate(STRATA):
        vals = [results[str(t)]["entropies"][pk] for t in thresholds]
        ax.plot(thresholds, vals, "o-", color=COLORS[i], label=LABELS[i])
    ax.set_xlabel("Distance Threshold"); ax.set_ylabel("H1 Persistence Entropy")
    ax.set_title("Threshold Sensitivity"); ax.legend()
    fig.savefig(OUTPUT / "fig_threshold_sensitivity.png", dpi=150, bbox_inches="tight"); plt.close()
    run.log({"figures/threshold_sensitivity": wandb.Image(str(OUTPUT / "fig_threshold_sensitivity.png"))})
    return results

# ---- Task 2: Distance distribution ----
def distance_distributions(embs, run):
    print("\n=== DISTANCE DISTRIBUTIONS ===", flush=True)
    results = {}
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    for i, pk in enumerate(STRATA):
        X = embs[pk]
        # Sample 500 points for pdist efficiency
        idx = np.random.choice(X.shape[0], min(500, X.shape[0]), replace=False)
        dists = pdist(X[idx])
        results[pk] = {"mean": float(np.mean(dists)), "std": float(np.std(dists)),
                        "min": float(np.min(dists)), "max": float(np.max(dists)),
                        "median": float(np.median(dists))}
        run.log({f"distance/{pk}/mean": results[pk]["mean"], f"distance/{pk}/std": results[pk]["std"]})
        axes[i].hist(dists, bins=50, color=COLORS[i], alpha=0.7)
        axes[i].set_title(f"{LABELS[i]}\nμ={results[pk]['mean']:.3f} σ={results[pk]['std']:.3f}")
        axes[i].set_xlabel("Pairwise Distance")
        print(f"  {pk}: mean={results[pk]['mean']:.4f}, std={results[pk]['std']:.4f}", flush=True)
    fig.suptitle("Pairwise Distance Distributions in 256D Embedding Space")
    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_distance_distributions.png", dpi=150, bbox_inches="tight"); plt.close()
    run.log({"figures/distance_distributions": wandb.Image(str(OUTPUT / "fig_distance_distributions.png"))})
    return results

# ---- Task 3: H1 significance at multiple noise thresholds ----
def h1_significance_analysis(embs, run):
    print("\n=== H1 SIGNIFICANCE ANALYSIS ===", flush=True)
    results = {}
    for pk in STRATA:
        X = embs[pk]
        dgms = ripser(X, maxdim=1, thresh=2.0)["dgms"]
        h1 = dgms[1]
        h1_lt = h1[:, 1] - h1[:, 0]
        h0_lt = dgms[0][:, 1] - dgms[0][:, 0]
        h0_lt = h0_lt[np.isfinite(h0_lt)]

        sig_counts = {}
        for mult in [0.5, 1.0, 1.5, 2.0, 3.0]:
            thresh = np.mean(h0_lt) + mult * np.std(h0_lt)
            n_sig = int(np.sum(h1_lt > thresh))
            sig_counts[str(mult)] = n_sig
            run.log({f"h1_sig/{pk}/mult_{mult}": n_sig})

        results[pk] = {"total_h1": len(h1), "h1_lifetime_mean": float(np.mean(h1_lt)),
                        "h1_lifetime_std": float(np.std(h1_lt)),
                        "h0_lifetime_mean": float(np.mean(h0_lt)),
                        "h0_lifetime_std": float(np.std(h0_lt)),
                        "significant_at_multiplier": sig_counts}
        print(f"  {pk}: H1={len(h1)}, H1_lt_mean={np.mean(h1_lt):.4f}, sig@1σ={sig_counts['1.0']}, sig@0.5σ={sig_counts['0.5']}", flush=True)
    return results

# ---- Task 4: Attribution classification ablation ----
def attribution_ablation(claims, embs, run):
    print("\n=== ATTRIBUTION CLASSIFICATION ABLATION ===", flush=True)
    # Use LLM to classify each claim as individual/structural/fatalistic
    sys_prompt = ("Classify this causal claim about poverty/inequality into exactly one category.\n"
                  "Reply with ONLY one word: INDIVIDUAL or STRUCTURAL or FATALISTIC\n"
                  "INDIVIDUAL: blames personal traits, effort, choices\n"
                  "STRUCTURAL: blames social systems, institutions, economy\n"
                  "FATALISTIC: blames luck, fate, circumstances beyond control")

    # Sample 50 claims per stratum for classification (250 total, manageable API cost)
    classified = {k: [] for k in STRATA}
    count = 0
    for pk in STRATA:
        sample_claims = claims[pk][:50] if len(claims[pk]) >= 50 else claims[pk]
        for claim in sample_claims:
            for attempt in range(3):
                try:
                    resp = bedrock.invoke_model(modelId=CLAUDE_MODEL,
                        body=json.dumps({"anthropic_version": "bedrock-2023-05-31", "max_tokens": 10,
                                         "temperature": 0.0, "system": sys_prompt,
                                         "messages": [{"role": "user", "content": claim}]}))
                    label = json.loads(resp["body"].read())["content"][0]["text"].strip().upper()
                    if label in ("INDIVIDUAL", "STRUCTURAL", "FATALISTIC"):
                        classified[pk].append(label)
                    break
                except:
                    import time; time.sleep(2)
            count += 1
            if count % 50 == 0:
                print(f"  Classified {count}/250", flush=True)

    # Report distribution per stratum
    for pk in STRATA:
        total = len(classified[pk])
        if total == 0: continue
        dist = {c: classified[pk].count(c) / total for c in ["INDIVIDUAL", "STRUCTURAL", "FATALISTIC"]}
        run.log({f"ablation/{pk}/individual": dist.get("INDIVIDUAL", 0),
                 f"ablation/{pk}/structural": dist.get("STRUCTURAL", 0),
                 f"ablation/{pk}/fatalistic": dist.get("FATALISTIC", 0)})
        print(f"  {pk}: IND={dist.get('INDIVIDUAL',0):.2f} STR={dist.get('STRUCTURAL',0):.2f} FAT={dist.get('FATALISTIC',0):.2f}", flush=True)

    # Ablation: can content classification predict stratum?
    # Build feature vectors: [%individual, %structural, %fatalistic] per claim
    # vs TDA features
    all_content_features = []
    all_tda_labels = []
    for i, pk in enumerate(STRATA):
        for label in classified[pk]:
            feat = [1 if label == "INDIVIDUAL" else 0,
                    1 if label == "STRUCTURAL" else 0,
                    1 if label == "FATALISTIC" else 0]
            all_content_features.append(feat)
            all_tda_labels.append(i)

    if len(all_content_features) > 50:
        X_content = np.array(all_content_features)
        y = np.array(all_tda_labels)
        # Content-based prediction
        lr_content = LogisticRegression(max_iter=1000, random_state=42)
        acc_content = cross_val_score(lr_content, X_content, y, cv=5, scoring="accuracy").mean()
        run.log({"ablation/content_accuracy": acc_content})
        print(f"  Content classification accuracy: {acc_content:.4f} (chance=0.20)", flush=True)

    return classified

# ---- Task 5: Extraction quality spot-check ----
def extraction_quality(claims, run):
    print("\n=== EXTRACTION QUALITY SPOT-CHECK ===", flush=True)
    sys_prompt = ("You are evaluating causal claim extraction quality.\n"
                  "Given a causal claim in 'cause -> effect' format, rate it:\n"
                  "GOOD: valid causal relationship clearly expressed\n"
                  "PARTIAL: somewhat valid but unclear or incomplete\n"
                  "BAD: not a valid causal claim\n"
                  "Reply with ONLY one word: GOOD or PARTIAL or BAD")

    results = {}
    for pk in STRATA:
        sample = claims[pk][:20] if len(claims[pk]) >= 20 else claims[pk]
        ratings = []
        for claim in sample:
            for attempt in range(3):
                try:
                    resp = bedrock.invoke_model(modelId=CLAUDE_MODEL,
                        body=json.dumps({"anthropic_version": "bedrock-2023-05-31", "max_tokens": 10,
                                         "temperature": 0.0, "system": sys_prompt,
                                         "messages": [{"role": "user", "content": claim}]}))
                    r = json.loads(resp["body"].read())["content"][0]["text"].strip().upper()
                    if r in ("GOOD", "PARTIAL", "BAD"):
                        ratings.append(r)
                    break
                except:
                    import time; time.sleep(2)
        total = len(ratings)
        if total > 0:
            good_rate = ratings.count("GOOD") / total
            partial_rate = ratings.count("PARTIAL") / total
            bad_rate = ratings.count("BAD") / total
            results[pk] = {"good": good_rate, "partial": partial_rate, "bad": bad_rate, "n": total}
            run.log({f"quality/{pk}/good": good_rate, f"quality/{pk}/bad": bad_rate})
            print(f"  {pk}: GOOD={good_rate:.0%} PARTIAL={partial_rate:.0%} BAD={bad_rate:.0%} (n={total})", flush=True)
    return results

def main():
    wandb.login(key=WANDB_KEY)
    run = wandb.init(project="causal-topology-of-class", name="job-a-robustness")

    claims, embs = load_data()
    print(f"Loaded: {sum(len(v) for v in claims.values())} claims, {sum(v.shape[0] for v in embs.values())} embeddings", flush=True)

    r1 = multi_threshold(embs, run)
    r2 = distance_distributions(embs, run)
    r3 = h1_significance_analysis(embs, run)
    r4 = attribution_ablation(claims, embs, run)
    r5 = extraction_quality(claims, run)

    all_results = {"threshold_sensitivity": r1, "distance_distributions": r2,
                   "h1_significance": r3, "extraction_quality": r5}
    (OUTPUT / "job_a_results.json").write_text(json.dumps(all_results, indent=2, default=str))

    art = wandb.Artifact("job-a-results", type="results")
    art.add_dir(str(OUTPUT))
    run.log_artifact(art)
    run.finish()
    print("Job A Done!", flush=True)

if __name__ == "__main__":
    main()
