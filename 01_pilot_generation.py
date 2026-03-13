"""
Pilot: Topological Complexity of Causal Reasoning Across Economic Strata
SageMaker Training Job + W&B logging
"""
import json, time, pickle, os, subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "/opt/ml/code/requirements.txt", "-q"])

import numpy as np
from pathlib import Path
import boto3
from botocore.config import Config
import wandb

# ---- Config ----
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
CLAUDE_MODEL = "global.anthropic.claude-opus-4-5-20251101-v1:0"
TITAN_EMBED_MODEL = "amazon.titan-embed-text-v2:0"
OUTPUT_DIR = Path("/opt/ml/model")
OUTPUT_DIR.mkdir(exist_ok=True)

WANDB_KEY = os.environ.get("WANDB_API_KEY", "")

boto_cfg = Config(read_timeout=120, connect_timeout=10, retries={"max_attempts": 5, "mode": "adaptive"})
bedrock = boto3.client("bedrock-runtime", region_name=REGION, config=boto_cfg)

ECONOMIC_PROFILES = {
    "factory_worker": "You are a factory assembly-line worker in the UK earning £1,800/month. You rent a council flat, have no savings, and sometimes struggle to pay bills.",
    "supermarket_cashier": "You are a supermarket cashier in the UK earning £9.50/hour. You are a single parent relying on government benefits to get by.",
    "teacher": "You are a secondary school teacher in the UK earning £35,000/year. You have a mortgage and modest savings.",
    "software_engineer": "You are a software engineer in the UK earning £85,000/year. You have an investment portfolio and a private pension.",
    "hedge_fund_partner": "You are a hedge fund partner in the UK earning over £500,000/year. You own properties in London and the countryside.",
}
STRATA_ORDER = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]
LABELS = ["Factory", "Cashier", "Teacher", "SWE", "HedgeFund"]
COLORS = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]

SOCIAL_PHENOMENA = [
    "Why do some people end up in long-term poverty?",
    "Why is the gap between rich and poor growing?",
    "Why do some communities have higher crime rates?",
    "Why is it so hard for young people to buy a home?",
]
SAMPLES_PER_CELL = 30  # 5×4×30 = 600 texts

# ---- API helpers ----
def call_claude(messages, system=None, temperature=0.9, max_tokens=300):
    body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
            "temperature": temperature, "messages": messages}
    if system:
        body["system"] = system
    for attempt in range(6):
        try:
            resp = bedrock.invoke_model(modelId=CLAUDE_MODEL, body=json.dumps(body))
            return json.loads(resp["body"].read())["content"][0]["text"]
        except Exception as e:
            wait = min(2 ** attempt + 1, 30)
            print(f"    Claude retry {attempt+1}/6 ({type(e).__name__}), wait {wait}s", flush=True)
            time.sleep(wait)
    return None

def call_titan_embed(text):
    for attempt in range(6):
        try:
            resp = bedrock.invoke_model(modelId=TITAN_EMBED_MODEL,
                                        body=json.dumps({"inputText": text[:2000], "dimensions": 256}))
            return json.loads(resp["body"].read())["embedding"]
        except Exception as e:
            time.sleep(min(2 ** attempt, 20))
    return None

# ---- Step 1: Generate attributions ----
def generate_attributions(run):
    cache = OUTPUT_DIR / "attributions.json"
    if cache.exists():
        print("Loading cached attributions", flush=True)
        return json.loads(cache.read_text())

    results = {k: [] for k in STRATA_ORDER}
    count = 0
    total = len(ECONOMIC_PROFILES) * len(SOCIAL_PHENOMENA) * SAMPLES_PER_CELL

    for pk, pd in ECONOMIC_PROFILES.items():
        for phenom in SOCIAL_PHENOMENA:
            for _ in range(SAMPLES_PER_CELL):
                prompt = (f"{pd}\n\nA friend asks you: {phenom}\n\n"
                          "Answer in your own words based on your life experience. Speak casually, 3-5 sentences.")
                text = call_claude([{"role": "user", "content": prompt}])
                if text:
                    results[pk].append({"phenomenon": phenom, "text": text})
                count += 1
                if count % 25 == 0:
                    print(f"  Generated {count}/{total}", flush=True)
                    run.log({"generation/progress": count / total, "generation/count": count})

    cache.write_text(json.dumps(results, indent=2))
    for k, v in results.items():
        run.log({f"generation/{k}_count": len(v)})
    return results

# ---- Step 2: Extract causal claims ----
def extract_causal_claims(attributions, run):
    cache = OUTPUT_DIR / "causal_claims.json"
    if cache.exists():
        print("Loading cached causal claims", flush=True)
        return json.loads(cache.read_text())

    sys_prompt = ("You are a causal relation extractor. Extract all causal claims from the text.\n"
                  "Format: cause -> effect\nChains: A -> B -> C\nCycles: A -> B -> A [CYCLE]\n"
                  "One claim per line. Nothing else.")
    results = {k: [] for k in STRATA_ORDER}
    count = 0
    total_texts = sum(len(v) for v in attributions.values())

    for pk, entries in attributions.items():
        for entry in entries:
            text = call_claude([{"role": "user", "content": entry["text"]}],
                               system=sys_prompt, temperature=0.0)
            if text:
                claims = [c.strip() for c in text.strip().split("\n") if "->" in c]
                results[pk].extend(claims)
            count += 1
            if count % 50 == 0:
                print(f"  Extracted from {count}/{total_texts} texts", flush=True)
                run.log({"extraction/progress": count / total_texts})

    cache.write_text(json.dumps(results, indent=2))
    total_claims = sum(len(v) for v in results.values())
    run.log({"extraction/total_claims": total_claims})
    for k, v in results.items():
        run.log({f"extraction/{k}_claims": len(v)})
    return results

# ---- Step 3: Embed ----
def embed_claims(causal_claims, run):
    cache = OUTPUT_DIR / "embeddings.pkl"
    if cache.exists():
        print("Loading cached embeddings", flush=True)
        with open(cache, "rb") as f:
            return pickle.load(f)

    results = {}
    count = 0
    total = sum(len(v) for v in causal_claims.values())

    for pk, claims in causal_claims.items():
        embs = []
        for claim in claims:
            e = call_titan_embed(claim)
            if e:
                embs.append(e)
            count += 1
            if count % 100 == 0:
                print(f"  Embedded {count}/{total}", flush=True)
                run.log({"embedding/progress": count / total})
        results[pk] = np.array(embs) if embs else np.empty((0, 256))
        print(f"  {pk}: {results[pk].shape}", flush=True)

    with open(cache, "wb") as f:
        pickle.dump(results, f)
    return results

# ---- Step 4: TDA ----
def compute_tda(embeddings, run):
    from ripser import ripser

    def persistence_entropy(dgm):
        lt = dgm[:, 1] - dgm[:, 0]
        lt = lt[np.isfinite(lt) & (lt > 0)]
        if len(lt) == 0:
            return 0.0
        p = lt / lt.sum()
        return -np.sum(p * np.log(p + 1e-12))

    def betti_auc(dgm, n_bins=100):
        lt = dgm[:, 1] - dgm[:, 0]
        dgm_f = dgm[np.isfinite(lt)]
        if len(dgm_f) == 0:
            return 0.0
        eps = np.linspace(0, dgm_f[:, 1].max(), n_bins)
        betti = np.array([np.sum((dgm_f[:, 0] <= e) & (dgm_f[:, 1] > e)) for e in eps])
        return np.trapezoid(betti, eps)

    results = {}
    for i, pk in enumerate(STRATA_ORDER):
        X = embeddings[pk]
        if X.shape[0] < 3:
            print(f"  {pk}: too few points ({X.shape[0]}), skipping", flush=True)
            continue
        print(f"  {pk}: {X.shape[0]} pts in {X.shape[1]}D", flush=True)
        dgms = ripser(X, maxdim=1, thresh=2.0)["dgms"]

        h0e = persistence_entropy(dgms[0])
        h1e = persistence_entropy(dgms[1])
        h0a = betti_auc(dgms[0])
        h1a = betti_auc(dgms[1])

        h0_lt = dgms[0][:, 1] - dgms[0][:, 0]
        h0_lt = h0_lt[np.isfinite(h0_lt)]
        thresh = np.mean(h0_lt) + np.std(h0_lt) if len(h0_lt) > 0 else 0
        h1_lt = dgms[1][:, 1] - dgms[1][:, 0]
        n_sig = int(np.sum(h1_lt > thresh))

        results[pk] = {
            "diagrams": dgms, "h0_entropy": h0e, "h1_entropy": h1e,
            "h0_betti_auc": h0a, "h1_betti_auc": h1a,
            "n_h1_features": len(dgms[1]), "n_significant_h1": n_sig,
            "n_points": X.shape[0],
        }
        run.log({
            f"tda/{pk}/h0_entropy": h0e, f"tda/{pk}/h1_entropy": h1e,
            f"tda/{pk}/h0_betti_auc": h0a, f"tda/{pk}/h1_betti_auc": h1a,
            f"tda/{pk}/n_h1_features": len(dgms[1]), f"tda/{pk}/n_significant_h1": n_sig,
            f"tda/{pk}/n_points": X.shape[0],
        })
        print(f"    H0_ent={h0e:.4f} H1_ent={h1e:.4f} H1_feat={len(dgms[1])} sig={n_sig}", flush=True)
    return results

# ---- Step 5: Stats ----
def statistical_tests(embeddings, tda_results, run):
    from ripser import ripser
    from persim import wasserstein as wdist
    from scipy.stats import spearmanr, kruskal

    print("\n=== STATISTICAL TESTS ===", flush=True)
    N_BOOT = 50
    boot_ent = {k: [] for k in STRATA_ORDER if k in tda_results}

    for pk in boot_ent:
        X = embeddings[pk]
        n = X.shape[0]
        for b in range(N_BOOT):
            Xb = X[np.random.choice(n, n, replace=True)]
            dgms = ripser(Xb, maxdim=1, thresh=2.0)["dgms"]
            lt = dgms[1][:, 1] - dgms[1][:, 0]
            lt = lt[lt > 0]
            ent = -np.sum((lt / lt.sum()) * np.log(lt / lt.sum() + 1e-12)) if len(lt) > 0 else 0.0
            boot_ent[pk].append(ent)
        m, s = np.mean(boot_ent[pk]), np.std(boot_ent[pk])
        print(f"  {pk}: H1_ent = {m:.4f} ± {s:.4f}", flush=True)
        run.log({f"bootstrap/{pk}/h1_entropy_mean": m, f"bootstrap/{pk}/h1_entropy_std": s})

    keys = [k for k in STRATA_ORDER if k in boot_ent]
    stat, p_kw = kruskal(*[boot_ent[k] for k in keys])
    print(f"Kruskal-Wallis: H={stat:.4f}, p={p_kw:.6f}", flush=True)
    run.log({"stats/kruskal_wallis_H": stat, "stats/kruskal_wallis_p": p_kw})

    ranks, ents = [], []
    for i, k in enumerate(keys):
        for e in boot_ent[k]:
            ranks.append(i)
            ents.append(e)
    rho, p_sp = spearmanr(ranks, ents)
    print(f"Spearman: rho={rho:.4f}, p={p_sp:.6f}", flush=True)
    run.log({"stats/spearman_rho": rho, "stats/spearman_p": p_sp})

    n_strata = len(keys)
    wmat = np.zeros((n_strata, n_strata))
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            if i < j:
                d = wdist(tda_results[ki]["diagrams"][1], tda_results[kj]["diagrams"][1])
                wmat[i, j] = wmat[j, i] = d
                run.log({f"wasserstein/{ki}_vs_{kj}": d})

    low_k, high_k = keys[0], keys[-1]
    low, high = boot_ent[low_k], boot_ent[high_k]
    pooled = np.sqrt((np.var(low) + np.var(high)) / 2)
    cohens_d = abs(np.mean(low) - np.mean(high)) / (pooled + 1e-12)
    print(f"Cohen's d ({low_k} vs {high_k}): {cohens_d:.4f}", flush=True)
    run.log({"stats/cohens_d": cohens_d})

    return {"bootstrap_entropies": boot_ent, "kruskal_wallis": {"H": stat, "p": p_kw},
            "spearman": {"rho": rho, "p": p_sp}, "wasserstein_matrix": wmat, "cohens_d": cohens_d}

# ---- Step 6: Baseline + Viz ----
def baseline_and_viz(embeddings, tda_results, stats, run):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    keys = [k for k in STRATA_ORDER if k in tda_results]
    all_X = np.vstack([embeddings[k] for k in keys])
    all_y = np.concatenate([[i] * len(embeddings[k]) for i, k in enumerate(keys)])

    km = KMeans(n_clusters=len(keys), random_state=42, n_init=10).fit_predict(all_X)
    ari = adjusted_rand_score(all_y, km)
    sil = silhouette_score(all_X, all_y) if len(set(all_y)) > 1 else 0
    print(f"K-means ARI={ari:.4f}, Silhouette={sil:.4f}", flush=True)
    run.log({"baseline/kmeans_ari": ari, "baseline/silhouette": sil})

    # UMAP
    X2d = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(all_X)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, k in enumerate(keys):
        m = all_y == i
        ax.scatter(X2d[m, 0], X2d[m, 1], c=COLORS[i], label=LABELS[i], alpha=0.5, s=15)
    ax.legend()
    ax.set_title("UMAP of Causal Claim Embeddings by Stratum")
    fig.savefig(OUTPUT_DIR / "fig1_umap.png", dpi=150, bbox_inches="tight")
    run.log({"figures/umap": wandb.Image(str(OUTPUT_DIR / "fig1_umap.png"))})
    plt.close()

    # Persistence diagrams
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 5))
    if len(keys) == 1:
        axes = [axes]
    for i, k in enumerate(keys):
        dgm = tda_results[k]["diagrams"][1]
        ax = axes[i]
        if len(dgm) > 0:
            ax.scatter(dgm[:, 0], dgm[:, 1], c=COLORS[i], alpha=0.6, s=20)
            mx = max(dgm[:, 1].max(), dgm[:, 0].max())
            ax.plot([0, mx], [0, mx], "k--", alpha=0.3)
        ax.set_title(f"{LABELS[i]}\nH1_ent={tda_results[k]['h1_entropy']:.3f}")
        ax.set_xlabel("Birth")
        ax.set_ylabel("Death")
    fig.suptitle("H1 Persistence Diagrams")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig2_persistence.png", dpi=150, bbox_inches="tight")
    run.log({"figures/persistence_diagrams": wandb.Image(str(OUTPUT_DIR / "fig2_persistence.png"))})
    plt.close()

    # Complexity vs rank
    boot = stats["bootstrap_entropies"]
    means = [np.mean(boot[k]) for k in keys]
    stds = [np.std(boot[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(range(len(keys)), means, yerr=stds, fmt="o-", color="darkblue", capsize=5, markersize=8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([LABELS[STRATA_ORDER.index(k)] for k in keys], rotation=30, ha="right")
    ax.set_ylabel("H1 Persistence Entropy")
    ax.set_title(f"H1 Entropy vs Economic Rank\nSpearman ρ={stats['spearman']['rho']:.3f}, p={stats['spearman']['p']:.4f}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_complexity.png", dpi=150, bbox_inches="tight")
    run.log({"figures/complexity_vs_rank": wandb.Image(str(OUTPUT_DIR / "fig3_complexity.png"))})
    plt.close()

    # Wasserstein heatmap
    wm = stats["wasserstein_matrix"]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(wm, cmap="YlOrRd")
    lbls = [LABELS[STRATA_ORDER.index(k)] for k in keys]
    ax.set_xticks(range(len(keys)))
    ax.set_yticks(range(len(keys)))
    ax.set_xticklabels(lbls, rotation=45, ha="right")
    ax.set_yticklabels(lbls)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{wm[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("Wasserstein Distance (H1)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4_wasserstein.png", dpi=150, bbox_inches="tight")
    run.log({"figures/wasserstein_heatmap": wandb.Image(str(OUTPUT_DIR / "fig4_wasserstein.png"))})
    plt.close()

    return {"ari": ari, "silhouette": sil}

# ---- Main ----
def main():
    wandb.login(key=WANDB_KEY)
    run = wandb.init(project="causal-topology-of-class", name="pilot-v2-full",
                     config={"claude_model": CLAUDE_MODEL, "titan_model": TITAN_EMBED_MODEL,
                             "samples_per_cell": SAMPLES_PER_CELL, "n_phenomena": len(SOCIAL_PHENOMENA),
                             "n_strata": len(STRATA_ORDER), "embed_dim": 256, "n_bootstrap": 200})

    print("=" * 60, flush=True)
    print("PILOT: Causal Topology of Class (SageMaker + W&B)", flush=True)
    print("=" * 60, flush=True)

    print("\n[1/6] Generating attributions...", flush=True)
    attr = generate_attributions(run)
    for k, v in attr.items():
        print(f"  {k}: {len(v)}", flush=True)

    print("\n[2/6] Extracting causal claims...", flush=True)
    claims = extract_causal_claims(attr, run)
    for k, v in claims.items():
        print(f"  {k}: {len(v)}", flush=True)

    print("\n[3/6] Embedding...", flush=True)
    embs = embed_claims(claims, run)

    print("\n[4/6] TDA...", flush=True)
    tda = compute_tda(embs, run)

    print("\n[5/6] Statistical tests...", flush=True)
    stats = statistical_tests(embs, tda, run)

    print("\n[6/6] Baseline & visualization...", flush=True)
    bl = baseline_and_viz(embs, tda, stats, run)

    # Summary
    print("\n" + "=" * 60, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 60, flush=True)
    d = stats["cohens_d"]
    print(f"Kruskal-Wallis p:  {stats['kruskal_wallis']['p']:.6f}", flush=True)
    print(f"Spearman rho:      {stats['spearman']['rho']:.4f}", flush=True)
    print(f"Cohen's d:         {d:.4f}", flush=True)
    print(f"K-means ARI:       {bl['ari']:.4f}", flush=True)
    print(f"Silhouette:        {bl['silhouette']:.4f}", flush=True)

    verdict = ("LARGE effect → Science Advances" if d > 0.5
               else "SMALL-MEDIUM effect → EPJ/CHR" if d > 0.2
               else "NEGLIGIBLE effect → reconsider")
    print(f">>> {verdict}", flush=True)
    run.log({"summary/verdict": verdict})

    summary = {
        "kruskal_wallis": stats["kruskal_wallis"],
        "spearman": {"rho": float(stats["spearman"]["rho"]), "p": float(stats["spearman"]["p"])},
        "cohens_d": float(d), "ari": float(bl["ari"]), "silhouette": float(bl["silhouette"]),
        "tda": {k: {kk: vv for kk, vv in v.items() if kk != "diagrams"} for k, v in tda.items()},
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    art = wandb.Artifact("pilot-results", type="results")
    art.add_dir(str(OUTPUT_DIR))
    run.log_artifact(art)
    run.finish()
    print("Done!", flush=True)

if __name__ == "__main__":
    main()
