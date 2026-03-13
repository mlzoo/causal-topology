# Causal Topology

Experiment code for studying distributional complexity of causal claim embeddings across LLM-simulated economic strata using persistent homology.

## Experiments

| Script | Description |
|--------|-------------|
| `01_pilot_generation.py` | Main pipeline: LLM text generation → causal claim extraction → embedding → TDA |
| `02_robustness.py` | Multi-threshold sensitivity, distance distributions, attribution ablation, extraction quality |
| `03_cohere_validation.py` | Cross-model validation with Cohere Embed v4 |
| `04_reddit_style.py` | Cross-style validation with Reddit-style prompts |
| `05_critical_controls.py` | Equal-size subsampling, quality filtering, H0 analysis |
| `06_random_baseline.py` | Random point cloud baseline comparison |
| `07_label_shuffle.py` | Label shuffle control experiment |

## Requirements

- Python 3.12+
- AWS Bedrock access (Claude Opus 4.5, Amazon Titan Embeddings v2, Cohere Embed v4)
- `ripser`, `persim`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `wandb`

Scripts 01–04 were run as AWS SageMaker Training Jobs. Scripts 05–07 were run locally.

## License

MIT
