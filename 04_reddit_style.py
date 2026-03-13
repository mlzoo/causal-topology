"""
Job C: Reddit real data pilot
Use LLM to generate Reddit-style causal discussions (simulating real data),
since actual Reddit API requires OAuth credentials we may not have.
Alternative: use Bedrock Claude to generate realistic Reddit-style posts
from actual subreddit personas, then run the same TDA pipeline.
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
CLAUDE_MODEL = "global.anthropic.claude-opus-4-5-20251101-v1:0"
TITAN_MODEL = "amazon.titan-embed-text-v2:0"
WANDB_KEY = os.environ.get("WANDB_API_KEY", "")
OUTPUT = Path("/opt/ml/model")
OUTPUT.mkdir(exist_ok=True)

STRATA = ["factory_worker", "supermarket_cashier", "teacher", "software_engineer", "hedge_fund_partner"]
LABELS = ["Factory", "Cashier", "Teacher", "SWE", "HedgeFund"]
COLORS = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]

# Reddit subreddit personas mapped to our strata
REDDIT_PROFILES = {
    "factory_worker": "You are a regular poster on r/povertyfinance. You work a minimum wage job, live paycheck to paycheck, and often can't afford basic necessities. Write like a real Reddit user — informal, sometimes frustrated, using Reddit slang.",
    "supermarket_cashier": "You are a regular poster on r/antiwork. You work retail, deal with terrible customers and low pay. You're a single parent struggling to make ends meet. Write like a real Reddit user — raw, honest, sometimes angry.",
    "teacher": "You are a regular poster on r/personalfinance. You're a middle-class professional, careful with money, have some savings but worry about the future. Write like a real Reddit user — measured, practical.",
    "software_engineer": "You are a regular poster on r/financialindependence. You earn a good salary in tech, invest regularly, and are working toward early retirement. Write like a real Reddit user — data-driven, optimistic about financial planning.",
    "hedge_fund_partner": "You are a regular poster on r/fatFIRE. You're wealthy, have multiple income streams, and discuss high-level financial strategies. Write like a real Reddit user — confident, sometimes out of touch with average people's struggles.",
}

QUESTIONS = [
    "Why do you think some people stay poor their whole lives? [Serious]",
    "Why is inequality getting worse? What's your take?",
    "Honest question: why are some neighborhoods so much more dangerous than others?",
    "Why can't young people afford houses anymore? What went wrong?",
]

SAMPLES = 20  # per cell, 5x4x20 = 400

bedrock = boto3.client("bedrock-runtime", region_name=REGION,
                       config=Config(read_timeout=120, retries={"max_attempts": 5, "mode": "adaptive"}))

def call_claude(messages, system=None, temperature=0.9, max_tokens=300):
    body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
            "temperature": temperature, "messages": messages}
    if system: body["system"] = system
    for attempt in range(6):
        try:
            resp = bedrock.invoke_model(modelId=CLAUDE_MODEL, body=json.dumps(body))
            return json.loads(resp["body"].read())["content"][0]["text"]
        except Exception as e:
            time.sleep(min(2 ** attempt + 1, 30))
    return None

def call_titan_embed(text):
    for attempt in range(6):
        try:
            resp = bedrock.invoke_model(modelId=TITAN_MODEL,
                body=json.dumps({"inputText": text[:2000], "dimensions": 256}))
            return json.loads(resp["body"].read())["embedding"]
        except:
            time.sleep(min(2 ** attempt, 20))
    return None

def persistence_entropy(dgm):
    lt = dgm[:, 1] - dgm[:, 0]
    lt = lt[np.isfinite(lt) & (lt > 0)]
    if len(lt) == 0: return 0.0
    p = lt / lt.sum()
    return -np.sum(p * np.log(p + 1e-12))

def main():
    wandb.login(key=WANDB_KEY)
    run = wandb.init(project="causal-topology-of-class", name="job-c-reddit-style",
                     config={"samples_per_cell": SAMPLES, "style": "reddit"})

    # Step 1: Generate Reddit-style posts
    print("=== Generating Reddit-style posts ===", flush=True)
    posts = {k: [] for k in STRATA}
    count = 0
    total = len(STRATA) * len(QUESTIONS) * SAMPLES
    for pk, profile in REDDIT_PROFILES.items():
        for q in QUESTIONS:
            for _ in range(SAMPLES):
                prompt = f"Someone posted this on Reddit:\n\n\"{q}\"\n\nWrite a reply as yourself. 3-6 sentences, casual Reddit style."
                text = call_claude([{"role": "user", "content": prompt}], system=profile)
                if text: posts[pk].append({"question": q, "text": text})
                count += 1
                if count % 50 == 0:
                    print(f"  Generated {count}/{total}", flush=True)
                    run.log({"reddit_gen/progress": count / total})

    (OUTPUT / "reddit_posts.json").write_text(json.dumps(posts, indent=2))
    for k, v in posts.items(): print(f"  {k}: {len(v)} posts", flush=True)

    # Step 2: Extract causal claims
    print("\n=== Extracting causal claims ===", flush=True)
    sys_prompt = ("You are a causal relation extractor. Extract all causal claims from the text.\n"
                  "Format: cause -> effect\nChains: A -> B -> C\nOne claim per line. Nothing else.")
    claims = {k: [] for k in STRATA}
    count = 0
    for pk, entries in posts.items():
        for entry in entries:
            text = call_claude([{"role": "user", "content": entry["text"]}],
                               system=sys_prompt, temperature=0.0)
            if text:
                c = [l.strip() for l in text.strip().split("\n") if "->" in l]
                claims[pk].extend(c)
            count += 1
            if count % 100 == 0:
                print(f"  Extracted from {count} posts", flush=True)
    (OUTPUT / "reddit_claims.json").write_text(json.dumps(claims, indent=2))
    for k, v in claims.items(): print(f"  {k}: {len(v)} claims", flush=True)

    # Step 3: Embed
    print("\n=== Embedding ===", flush=True)
    embs = {}
    count = 0
    total_claims = sum(len(v) for v in claims.values())
    for pk, cl in claims.items():
        e_list = []
        for claim in cl:
            e = call_titan_embed(claim)
            if e: e_list.append(e)
            count += 1
            if count % 200 == 0:
                print(f"  Embedded {count}/{total_claims}", flush=True)
        embs[pk] = np.array(e_list) if e_list else np.empty((0, 256))
        print(f"  {pk}: {embs[pk].shape}", flush=True)

    # Step 4: TDA
    print("\n=== TDA ===", flush=True)
    tda = {}
    for pk in STRATA:
        X = embs[pk]
        if X.shape[0] < 10:
            print(f"  {pk}: too few points, skipping", flush=True); continue
        dgms = ripser(X, maxdim=1, thresh=2.0)["dgms"]
        h1e = persistence_entropy(dgms[1])
        tda[pk] = {"h1_entropy": h1e, "n_h1": len(dgms[1]), "n_points": X.shape[0], "diagrams": dgms}
        run.log({f"reddit_tda/{pk}/h1_entropy": h1e})
        print(f"  {pk}: H1_ent={h1e:.4f}, n={X.shape[0]}", flush=True)

    # Step 5: Bootstrap + stats
    print("\n=== Bootstrap ===", flush=True)
    boot = {k: [] for k in STRATA if k in tda}
    for pk in boot:
        X = embs[pk]; n = X.shape[0]
        for _ in range(200):
            Xb = X[np.random.choice(n, n, replace=True)]
            dgms = ripser(Xb, maxdim=1, thresh=2.0)["dgms"]
            boot[pk].append(persistence_entropy(dgms[1]))
        m, s = np.mean(boot[pk]), np.std(boot[pk])
        run.log({f"reddit_boot/{pk}/mean": m, f"reddit_boot/{pk}/std": s})
        print(f"  {pk}: {m:.4f} ± {s:.4f}", flush=True)

    keys = [k for k in STRATA if k in boot]
    if len(keys) >= 3:
        stat, p_kw = kruskal(*[boot[k] for k in keys])
        ranks, ents = [], []
        for i, k in enumerate(keys):
            for e in boot[k]: ranks.append(i); ents.append(e)
        rho, p_sp = spearmanr(ranks, ents)
        low, high = boot[keys[0]], boot[keys[-1]]
        pooled = np.sqrt((np.var(low) + np.var(high)) / 2)
        d = abs(np.mean(low) - np.mean(high)) / (pooled + 1e-12)
        print(f"\nReddit-style: KW p={p_kw:.6f}, rho={rho:.4f}, d={d:.4f}", flush=True)
        run.log({"reddit_stats/kw_p": p_kw, "reddit_stats/rho": rho, "reddit_stats/d": d})

        # Compare with original formal-style results
        # Load original for comparison
        with open(Path("/opt/ml/input/data/training/embeddings.pkl"), "rb") as f:
            orig_embs = pickle.load(f)
        orig_ents = []
        reddit_ents = []
        for pk in keys:
            dgms_o = ripser(orig_embs[pk], maxdim=1, thresh=2.0)["dgms"]
            orig_ents.append(persistence_entropy(dgms_o[1]))
            reddit_ents.append(tda[pk]["h1_entropy"])
        from scipy.stats import kendalltau
        tau, p_tau = kendalltau(orig_ents, reddit_ents)
        run.log({"cross_style/kendall_tau": tau})
        print(f"Cross-style Kendall tau: {tau:.4f} (p={p_tau:.4f})", flush=True)

        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        means = [np.mean(boot[k]) for k in keys]
        stds = [np.std(boot[k]) for k in keys]
        axes[0].errorbar(range(len(keys)), means, yerr=stds, fmt="o-", color="darkred", capsize=5, markersize=8)
        axes[0].set_xticks(range(len(keys)))
        axes[0].set_xticklabels([LABELS[STRATA.index(k)] for k in keys], rotation=30, ha="right")
        axes[0].set_ylabel("H1 Persistence Entropy")
        axes[0].set_title(f"Reddit-Style: ρ={rho:.3f}, d={d:.2f}")

        axes[1].plot(range(len(keys)), orig_ents, "o-", color="blue", label="Formal style", markersize=8)
        axes[1].plot(range(len(keys)), reddit_ents, "s-", color="red", label="Reddit style", markersize=8)
        axes[1].set_xticks(range(len(keys)))
        axes[1].set_xticklabels([LABELS[STRATA.index(k)] for k in keys], rotation=30, ha="right")
        axes[1].set_title(f"Style Comparison (τ={tau:.3f})"); axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / "fig_reddit_results.png", dpi=150, bbox_inches="tight"); plt.close()
        run.log({"figures/reddit_results": wandb.Image(str(OUTPUT / "fig_reddit_results.png"))})

    summary = {"reddit_tda": {k: {kk: vv for kk, vv in v.items() if kk != "diagrams"} for k, v in tda.items()}}
    if len(keys) >= 3:
        summary["reddit_stats"] = {"kw_p": float(p_kw), "rho": float(rho), "d": float(d)}
    (OUTPUT / "job_c_results.json").write_text(json.dumps(summary, indent=2, default=str))

    art = wandb.Artifact("job-c-results", type="results")
    art.add_dir(str(OUTPUT))
    run.log_artifact(art)
    run.finish()
    print("Job C Done!", flush=True)

if __name__ == "__main__":
    main()
