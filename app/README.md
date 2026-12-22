---
title: Which Words Drive the Prediction
emoji: 🔎
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: IG, Attention Rollout and SHAP on DistilBERT, live
---

# Which words drive the prediction?

Type a sentence, get the sentiment prediction, and see which tokens three
attribution methods blame: Integrated Gradients (Captum), Attention Rollout
(Abnar & Zuidema) and Kernel SHAP over token masks.

This app reproduces and extends **arXiv:2604.15371**, *Applied Explainability
for Large Language Models: A Comparative Study* by Venkata Abhinandan
Kancharla, and its code at
[abhinandan6123/Applied_XAI_for_LLMs](https://github.com/abhinandan6123/Applied_XAI_for_LLMs) (MIT).

Model: `distilbert-base-uncased-finetuned-sst-2-english`. The paper's own
fine-tune (90.83% SST-2 dev accuracy in the reproduction run) is what the
recorded results in the repository come from.

Built by Minakshi Adhiya.
