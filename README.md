# Which words drive the prediction?

Gradient, attention and Shapley attributions on a DistilBERT sentiment classifier, and why a high attention weight is not evidence of a reason.

**Live demo:** `app/` in this repo, deployed as a Hugging Face Space (link below)
**Paper this reproduces:** [arXiv:2604.15371](https://arxiv.org/abs/2604.15371), *Applied Explainability for Large Language Models: A Comparative Study*
**Recorded results:** [XAI_Project on Google Drive](https://drive.google.com/drive/folders/1QxMhb3-57U8kACyIY88jgQsTAoEeZ48t)

---

## What this is

The paper compares three ways of explaining a DistilBERT sentiment classifier: Integrated Gradients (gradient-based), Attention Rollout (attention-based) and SHAP (model-agnostic). Its released code runs each in a separate notebook, and the paper's own conclusion is that gradient attributions track prediction-relevant features while attention-based methods are cheaper but less aligned.

This repository is a clean re-run of that study on free hardware, plus one test the paper never runs: put the three methods on the *same sentence, same model, same tokens* and look at what each one blames.

## The result

DistilBERT fine-tuned on SST-2, 2 epochs, best epoch kept: **90.83% validation accuracy**, eval loss 0.2939, 23.9 minutes on a free Colab T4, 8420 steps.

On *"The movie was absolutely wonderful and engaging."* the model is 99.87% positive. The three methods disagree about why:

| method | top tokens | what it says |
|---|---|---|
| Integrated Gradients | wonderful 1.258, absolutely 0.643, and 0.639, engaging 0.635 | the sentiment-bearing words |
| Attention Rollout | `[CLS]` 0.353, `[SEP]` 0.301, "." 0.093, the 0.049 | **65.4% of the mass sits on two tokens that carry no lexical content** |
| SHAP (sentence level, as in the paper) | +0.473 toward positive, base value 0.4747/0.5253 | the sentence is positive, no word-level answer |

Only two tokens appear in both top-five lists, and both are function words ("." and "and"); none of *wonderful*, *absolutely* or *engaging* reaches rollout's top five, and the strongest content word, *wonderful*, ranks sixth at 0.0398. Rollout's mass concentrates on `[CLS]` and `[SEP]` because those are the tokens the transformer routes information through, not because they mean anything. Read as an explanation, the attention map says "the" and "and" drove a prediction that hinges on *wonderful*.

The live demo therefore adds a fourth view the paper does not have: **token-level Kernel SHAP**, which masks tokens one at a time and reports each one's marginal effect on the predicted class, so it can be read next to Integrated Gradients on equal terms.

## Run it yourself

Four Colab notebooks, each public and runnable without an account beyond Google's:

| notebook | what it does | runtime |
|---|---|---|
| [01 · Fine-tune DistilBERT on SST-2](https://colab.research.google.com/drive/1ZgF8Z6LjqHRRU1FdjOTTn5etfpwr61jm) | trains the checkpoint every other notebook loads | ~24 min on a T4 |
| [02 · Integrated Gradients](https://colab.research.google.com/drive/1I_RbgdAhJE_KNKosez3zddifXLk1r6eC) | Captum IG, per-token attribution, bar plot | seconds |
| [03 · Attention Rollout](https://colab.research.google.com/drive/1j78jrqmEq5sOvWBaoP8rmdn6u4ufIEsF) | identity-augmented rollout across 6 layers | seconds |
| [04 · SHAP](https://colab.research.google.com/drive/1yx_g80ALSqUAxZRXYtBEZZHQZp2ukh9i) | sentence-level Kernel SHAP, then token-level | ~1 min |

Notebook 01 writes the fine-tune to `MyDrive/XAI_Project/checkpoints/distilbert_sst2`; notebooks 02–04 load it, and fall back to the public `distilbert-base-uncased-finetuned-sst-2-english` checkpoint if it is missing, so they run end to end on a fresh account.

Three fixes were needed to make the paper's training notebook run on current Colab, all documented inside notebook 01: the dataset id is now `nyu-mll/glue` (`datasets` 5.x rejects bare `glue`), `compute_metrics` must be defined before `Trainer(...)` or the first call raises `NameError`, and the checkpoint has to be written to Drive because a Colab runtime restart wipes local disk. The paper's SHAP bar plot also raises `TypeError: only 0-dimensional arrays can be converted to Python scalars` on current SHAP; notebook 04 draws from the raw values instead.

## The demo

`app/` is a Dash app that loads a DistilBERT SST-2 checkpoint and runs all three explainers on whatever sentence you type, plotting the three attributions inline. It is deployed as a Docker Space on free CPU (URL to follow once the Space is up).

The Space loads `distilbert-base-uncased-finetuned-sst-2-english` rather than the fine-tune from notebook 01, because the 247 MB checkpoint produced by the December run did not survive the Colab session it was trained in. With that checkpoint the same sentence reproduces the finding: `[CLS]`+`[SEP]` hold 66.0% of the rollout mass, and Integrated Gradients still points at *wonderful*, *engaging* and *absolutely*. To run the demo on the exact fine-tune, run notebook 01, put the checkpoint in the Space, and set `MODEL_ID` to its path.

## Repository layout

```
notebooks/    the four Colab notebooks, as .ipynb
app/          Dash app, Dockerfile and Space config
results/      the recorded JSON and PNG artifacts from the 21 Dec 2026 run
```

`results/manifest.json` carries the size and SHA-256 of every artifact as it left the Colab runtime, so the files here can be checked against what actually ran.

## What is reproduced and what is new

Reproduced: the training setup, the three explainer implementations, and the paper's conclusion that gradient attribution is more aligned with prediction-relevant features than attention.

New here: the head-to-head comparison on one sentence with one model, the quantification of `[CLS]`/`[SEP]` mass in rollout (65.4%), the token-level Kernel SHAP view, and a runnable demo. The framing came from a poster for IIT Guwahati's AI Confluence 2026 (ImpactAI track).

## Credit

This work reproduces and extends:

- **Paper:** *Applied Explainability for Large Language Models: A Comparative Study*, Venkata Abhinandan Kancharla (NRI Institute of Technology), [arXiv:2604.15371](https://arxiv.org/abs/2604.15371), DOI [10.5281/zenodo.19096514](https://doi.org/10.5281/zenodo.19096514). Preprint, not peer reviewed.
- **Code:** [abhinandan6123/Applied_XAI_for_LLMs](https://github.com/abhinandan6123/Applied_XAI_for_LLMs), MIT licensed. The training and explainer code in `notebooks/` is derived from it; the fixes, the token-level SHAP and the app are new.
- **Methods:** Integrated Gradients (Sundararajan et al., 2017) via [Captum](https://captum.ai); Attention Rollout (Abnar & Zuidema, ACL 2020); Kernel SHAP (Lundberg & Lee, 2017) via [SHAP](https://shap.readthedocs.io).

## License

MIT. See [LICENSE](LICENSE).
