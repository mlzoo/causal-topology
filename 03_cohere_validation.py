"""
Job B: Cohere Embed v4 — second embedding model validation
Re-embed all causal claims with Cohere, rerun TDA, compare with Titan results.
"""
import json, os, pickle, subprocess, sys, time
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "/opt/ml/code/requirements.txt", "-q"])

import numpy as np
from pathlib import Path
import boto3
from botocore.config import Config
import wandb
from ripser import ripser
from persim import wasserstein as wdist
from scipy.stats import spearmanr, kruskal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap

REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
COHERE_MODEL = "us.cohere.embed-v4:0"
WANDB_KEY = os.environ.get("WANDB_API_KEY", "")
OUTPUT = Path("/opt/ml/model")
OUTPUT.mkdir(exist_ok=True)
INPUT = Path("/opt/ml/input/data/training")

STRATA = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]
LABELS = ["Factory", "Cashier", "Teacher", "SWE", "HedgeFund"]
COLORS = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]

bedrock = boto3.client("bedrock-runtime", region_name=REGION,
                       config=Config(read_timeout=120, retries={"max_attempts": 5, "mode": "adaptive"}))

def persistence_entropy(dgm):
    lt = dgm[:, 1] - dgm[:, 0]
    lt = lt[np.isfinite(lt) & (lt > 0)]
    if len(lt) == 0: return 0.0
    p = lt / lt.sum()
    return -np.sum(p * np.log(p + 1e-12))

def call_cohere_embed(texts_batch):
    """Embed a batch of texts using Cohere Embed v4."""
    for attempt in range(6):
        try:
            resp = bedrock.invoke_model(modelId=COHERE_MODEL,
                body=json.dumps({"texts": texts_batch, "input_type": "search_document",
                                 "embedding_types": ["float"]}))
            result = json.loads(resp["body"].read())
            return result["embeddings"]["float"]
        except Exception as e:
            wait = min(2 ** attempt + 1, 30)
            print(f"    Cohere retry {attempt+1}/6 ({type(e).__name__}), wait {wait}s", flush=True)
            time.sleep(wait)
    return None

def main():
    wandb.login(key=WANDB_KEY)
    run = wandb.init(project="causal-topology-of-class", name="job-b-cohere-embed",
                     config={"embed_model": COHERE_MODEL})

    claims = json.loads((INPUT / "causal_claims.json").read_text())
    print(f"Loaded {sum(len(v) for v in claims.values())} claims", flush=True)

    # Embed with Cohere in batches of 96
    cohere_embs = {}
    count = 0
    total = sum(len(v) for v in claims.values())
    for pk in STRATA:
        all_embs = []
        batch = []
        for claim in claims[pk]:
            batch.append(claim[:2000])
            if len(batch) == 96:
                result = call_cohere_embed(batch)
                if result:
                    all_embs.extend(result)
                count += len(batch)
                batch = []
                if count % 500 == 0:
                    print(f"  Embedded {count}/{total}", flush=True)
        if batch:
            result = call_cohere_embed(batch)
            if result:
                all_embs.extend(result)
            count += len(batch)
        cohere_embs[pk] = np.array(all_embs)
        print(f"  {pk}: {cohere_embs[pk].shape}", flush=True)

    with open(OUTPUT / "cohere_embeddings.pkl", "wb") as f:
        pickle.dump(cohere_embs, f)

    # TDA on Cohere embeddings
    print("\n=== TDA (Cohere) ===", flush=True)
    tda_results = {}
    for pk in STRATA:
        X = cohere_embs[pk]
        if X.shape[0] < 3: continue
        dgms = ripser(X, maxdim=1, thresh=2.0)["dgms"]
        h1e = persistence_entropy(dgms[1])
        tda_results[pk] = {"h1_entropy": h1e, "n_h1": len(dgms[1]), "n_points": X.shape[0], "embed_dim": X.shape[1]}
        run.log({f"cohere_tda/{pk}/h1_entropy": h1e, f"cohere_tda/{pk}/n_h1": len(dgms[1])})
        print(f"  {pk}: H1_ent={h1e:.4f}, H1_feat={len(dgms[1])}", flush=True)

    # Bootstrap
    print("\n=== Bootstrap (Cohere) ===", flush=True)
    N_BOOT = 200
    boot_ent = {k: [] for k in STRATA if k in tda_results}
    for pk in boot_ent:
        X = cohere_embs[pk]
        n = X.shape[0]
        for _ in range(N_BOOT):
            Xb = X[np.random.choice(n, n, replace=True)]
            dgms = ripser(Xb, maxdim=1, thresh=2.0)["dgms"]
            boot_ent[pk].append(persistence_entropy(dgms[1]))
        m, s = np.mean(boot_ent[pk]), np.std(boot_ent[pk])
        run.log({f"cohere_bootstrap/{pk}/mean": m, f"cohere_bootstrap/{pk}/std": s})
        print(f"  {pk}: {m:.4f} ± {s:.4f}", flush=True)

    keys = [k for k in STRATA if k in boot_ent]
    stat, p_kw = kruskal(*[boot_ent[k] for k in keys])
    ranks, ents = [], []
    for i, k in enumerate(keys):
        for e in boot_ent[k]: ranks.append(i); ents.append(e)
    rho, p_sp = spearmanr(ranks, ents)
    low, high = boot_ent[keys[0]], boot_ent[keys[-1]]
    pooled = np.sqrt((np.var(low) + np.var(high)) / 2)
    d = abs(np.mean(low) - np.mean(high)) / (pooled + 1e-12)

    print(f"\nCohere Results: KW p={p_kw:.6f}, rho={rho:.4f}, d={d:.4f}", flush=True)
    run.log({"cohere_stats/kw_p": p_kw, "cohere_stats/spearman_rho": rho, "cohere_stats/cohens_d": d})

    # Compare with Titan
    with open(INPUT / "embeddings.pkl", "rb") as f:
        titan_embs = pickle.load(f)
    titan_ents = []
    cohere_ents_list = []
    for pk in keys:
        dgms_t = ripser(titan_embs[pk], maxdim=1, thresh=2.0)["dgms"]
        titan_ents.append(persistence_entropy(dgms_t[1]))
        cohere_ents_list.append(tda_results[pk]["h1_entropy"])

    # Rank consistency
    from scipy.stats import kendalltau
    tau, p_tau = kendalltau(titan_ents, cohere_ents_list)
    run.log({"cross_model/kendall_tau": tau, "cross_model/kendall_p": p_tau})
    print(f"Cross-model Kendall tau: {tau:.4f} (p={p_tau:.4f})", flush=True)

    # Plot comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    x = range(len(keys))
    ax.plot(x, titan_ents, "o-", color="blue", label="Titan", markersize=8)
    ax.plot(x, cohere_ents_list, "s-", color="red", label="Cohere", markersize=8)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[STRATA.index(k)] for k in keys], rotation=30, ha="right")
    ax.set_ylabel("H1 Persistence Entropy"); ax.set_title(f"Cross-Model Comparison\nKendall τ={tau:.3f}")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT / "fig_cross_model.png", dpi=150, bbox_inches="tight"); plt.close()
    run.log({"figures/cross_model": wandb.Image(str(OUTPUT / "fig_cross_model.png"))})

    # UMAP
    all_X = np.vstack([cohere_embs[k] for k in keys])
    all_y = np.concatenate([[i]*len(cohere_embs[k]) for i, k in enumerate(keys)])
    X2d = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(all_X)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, k in enumerate(keys):
        m = all_y == i
        ax.scatter(X2d[m, 0], X2d[m, 1], c=COLORS[i], label=LABELS[STRATA.index(k)], alpha=0.5, s=15)
    ax.legend(); ax.set_title("UMAP (Cohere Embed v4)")
    fig.savefig(OUTPUT / "fig_cohere_umap.png", dpi=150, bbox_inches="tight"); plt.close()
    run.log({"figures/cohere_umap": wandb.Image(str(OUTPUT / "fig_cohere_umap.png"))})

    summary = {"cohere_tda": {k: v for k, v in tda_results.items()},
               "cohere_stats": {"kw_p": float(p_kw), "rho": float(rho), "d": float(d)},
               "cross_model": {"kendall_tau": float(tau), "kendall_p": float(p_tau)}}
    (OUTPUT / "job_b_results.json").write_text(json.dumps(summary, indent=2))

    art = wandb.Artifact("job-b-results", type="results")
    art.add_dir(str(OUTPUT))
    run.log_artifact(art)
    run.finish()
    print("Job B Done!", flush=True)

if __name__ == "__main__":
    main()
