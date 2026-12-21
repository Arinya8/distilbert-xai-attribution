# Recorded artifacts

Everything here came out of the Colab runtime during the 21 December 2026 run and was pulled out of the
session over a tunnel, then checked against `manifest.json` by SHA-256.

| file | what it is |
|---|---|
| `ig_attributions.json` | per-token Integrated Gradients scores for the two test sentences, plus the convergence delta |
| `attention_rollout_scores.json` | `[CLS]` rollout attention over the 10 tokens, 6 layers, 12 heads |
| `shap_values.json` | sentence-level Kernel SHAP values, base values and data |
| `run.log` | the runtime's own log, including training time and the final eval line |
| `manifest.json` | size and SHA-256 of every artifact as it left the runtime |
| `ig_example.png`, `attention_rollout.png` | the plots the run produced |
| `shap_example.html` | SHAP's interactive text plot for the first sentence |

Two files listed in `manifest.json` are not here. `distilbert_sst2.zip` is the 247 MB fine-tuned
checkpoint: the transfer out of the Colab runtime was still running when the session ended, so the weights
no longer exist anywhere. `train_metrics.json` was uploaded to Drive but the stored copy can no longer be
downloaded, so the training numbers are taken from `run.log`, which records the same final eval
(accuracy 0.908257, loss 0.293868) and the 23.9 minute training time.
