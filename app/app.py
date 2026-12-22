"""Which words drive the prediction?

A live demo of three attribution methods on a DistilBERT sentiment classifier:
Integrated Gradients, Attention Rollout and Kernel SHAP.

Reproduces and extends arXiv:2604.15371 ("Applied Explainability for Large
Language Models: A Comparative Study", Venkata Abhinandan Kancharla) and the
code at github.com/abhinandan6123/Applied_XAI_for_LLMs (MIT).
"""

import functools
import os

import numpy as np
import plotly.graph_objects as go
import torch
from dash import Dash, Input, Output, State, dcc, html
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

MODEL_ID = os.environ.get("MODEL_ID", "distilbert-base-uncased-finetuned-sst-2-english")
MAX_LEN = 128
DEVICE = torch.device("cpu")

LABELS = {0: "negative", 1: "positive"}
COLOR_POS = "#c0392b"
COLOR_NEG = "#2471a3"
INK = "#1c1c1c"
MUTED = "#6b6b6b"


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_ID)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_ID, output_attentions=True
    )
    model.eval()
    model.to(DEVICE)
    return tokenizer, model


def _encode(text):
    tokenizer, _ = load_model()
    enc = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=MAX_LEN, padding=False
    )
    return tokenizer, enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


def predict(text):
    _, model = load_model()
    _, ids, mask = _encode(text)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs


# --------------------------------------------------------------------------
# 1. Integrated Gradients (Captum)
# --------------------------------------------------------------------------
def integrated_gradients(text, steps=64):
    tokenizer, model = load_model()
    _, ids, mask = _encode(text)
    target, _ = predict(text)

    embeddings = model.distilbert.embeddings.word_embeddings(ids)
    baseline_ids = torch.full_like(ids, tokenizer.pad_token_id)
    baseline = model.distilbert.embeddings.word_embeddings(baseline_ids)

    def forward(inputs_embeds, attention_mask):
        return model(inputs_embeds=inputs_embeds, attention_mask=attention_mask).logits

    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(forward)
    attrs, delta = ig.attribute(
        inputs=embeddings,
        baselines=baseline,
        additional_forward_args=(mask,),
        target=target,
        n_steps=steps,
        return_convergence_delta=True,
    )
    scores = attrs.sum(dim=-1)[0].detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(ids[0])
    return tokens, scores, float(delta.detach().cpu().numpy().reshape(-1)[0])


# --------------------------------------------------------------------------
# 2. Attention Rollout (Abnar & Zuidema)
# --------------------------------------------------------------------------
def attention_rollout(text):
    tokenizer, model = load_model()
    _, ids, mask = _encode(text)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    attentions = torch.stack(out.attentions).squeeze(1)  # layers, heads, seq, seq
    mean_heads = attentions.mean(dim=1)  # layers, seq, seq
    n = mean_heads.size(-1)
    eye = torch.eye(n)
    augmented = mean_heads + eye
    augmented = augmented / augmented.sum(dim=-1, keepdim=True)
    rollout = augmented[0]
    for i in range(1, augmented.size(0)):
        rollout = torch.matmul(augmented[i], rollout)
    scores = rollout[0].detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(ids[0])
    return tokens, scores


# --------------------------------------------------------------------------
# 3. Kernel SHAP over token masks
# --------------------------------------------------------------------------
def shapley_tokens(text):
    import shap

    tokenizer, model = load_model()
    _, ids, mask = _encode(text)
    ids_row = ids[0]
    mask_row = mask[0]

    def f(mask_matrix):
        mask_matrix = np.asarray(mask_matrix)
        batch_ids = ids_row.unsqueeze(0).repeat(mask_matrix.shape[0], 1)
        batch_mask = torch.tensor(mask_matrix, dtype=torch.long) * mask_row.unsqueeze(0)
        with torch.no_grad():
            logits = model(input_ids=batch_ids, attention_mask=batch_mask).logits
        return torch.softmax(logits, dim=-1).numpy()

    # long inputs make Kernel SHAP expensive on CPU: cap at the first 40 tokens
    if ids_row.shape[0] > 40:
        ids_row = ids_row[:40]
        mask_row = mask_row[:40]
    target, _ = predict(text)
    explainer = shap.KernelExplainer(f, np.zeros((1, ids_row.shape[0])))
    nsamples = min(512, 2 ** int(ids_row.shape[0]))
    values = explainer.shap_values(
        np.ones((1, ids_row.shape[0])), nsamples=nsamples, silent=True
    )
    values = np.array(values)
    if values.ndim == 3:  # (samples, features, classes)
        values = values[0, :, target]
    else:
        values = values[0]
    tokens = tokenizer.convert_ids_to_tokens(ids_row)
    return tokens, np.asarray(values, dtype=float)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def bar(tokens, scores, title, subtitle):
    fig = go.Figure(
        go.Bar(
            x=tokens,
            y=scores,
            marker_color=[COLOR_POS if s >= 0 else COLOR_NEG for s in scores],
            hovertemplate="%{x}<br>score %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"<b>{title}</b><br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>"),
        height=330,
        margin=dict(l=50, r=20, t=70, b=70),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=INK),
        yaxis=dict(title="attribution", zeroline=True, zerolinecolor="#bbbbbb", gridcolor="#eeeeee"),
        xaxis=dict(tickangle=-40),
        showlegend=False,
    )
    return fig


def empty_fig(msg):
    fig = go.Figure()
    fig.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[dict(text=msg, showarrow=False, font=dict(color=MUTED, size=13))],
        paper_bgcolor="white",
    )
    return fig


def explain(text):
    label, probs = predict(text)
    tokens, ig_scores, delta = integrated_gradients(text)
    _, rollout_scores = attention_rollout(text)
    shap_tokens, shap_scores = shapley_tokens(text)

    cls_share = 0.0
    for t, s in zip(tokens, rollout_scores):
        if t in ("[CLS]", "[SEP]"):
            cls_share += float(s)

    badge = f"{LABELS[label]}  {probs[label]*100:.2f}%"
    badge_color = COLOR_POS if label == 1 else COLOR_NEG
    meta = (
        f"P(negative) {probs[0]*100:.2f}%   ·   P(positive) {probs[1]*100:.2f}%   ·   "
        f"[CLS]+[SEP] hold {cls_share*100:.1f}% of rollout mass   ·   "
        f"IG convergence delta {delta:+.4f}"
    )
    return (
        badge,
        badge_color,
        meta,
        bar(tokens, ig_scores, "Integrated Gradients", "gradient path from the pad baseline to the input, summed over embedding dims"),
        bar(tokens, rollout_scores, "Attention Rollout", "attention from [CLS] after the identity-augmented rollout across 6 layers"),
        bar(shap_tokens, shap_scores, "Kernel SHAP (token level)", "Shapley value of each token under Kernel SHAP with an all-pad background (first 40 tokens on long input)"),
    )


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
EXAMPLES = [
    "The movie was absolutely wonderful and engaging.",
    "The film was dull, boring, and poorly executed.",
    "A quiet, patient film that rewards the wait.",
    "Two hours I will never get back.",
]

app = Dash(__name__)
server = app.server

app.layout = html.Div(
    style=dict(
        fontFamily="Inter, system-ui, -apple-system, sans-serif",
        color=INK,
        maxWidth="1120px",
        margin="0 auto",
        padding="28px 22px 60px",
        background="white",
    ),
    children=[
        html.Div(
            [
                html.H1(
                    "Which words drive the prediction?",
                    style=dict(fontSize="30px", margin="0 0 6px", letterSpacing="-0.4px"),
                ),
                html.P(
                    "Gradient, attention and Shapley attributions on a DistilBERT sentiment classifier, "
                    "computed live on whatever sentence you type.",
                    style=dict(color=MUTED, margin="0 0 4px", fontSize="15px"),
                ),
                html.P(
                    [
                        "Reproduction and extension of ",
                        html.A(
                            "arXiv:2604.15371",
                            href="https://arxiv.org/abs/2604.15371",
                            target="_blank",
                            style=dict(color=COLOR_NEG),
                        ),
                        " (Kancharla, Applied Explainability for Large Language Models) and its ",
                        html.A(
                            "code",
                            href="https://github.com/abhinandan6123/Applied_XAI_for_LLMs",
                            target="_blank",
                            style=dict(color=COLOR_NEG),
                        ),
                        ". Built by Minakshi Adhiya.",
                    ],
                    style=dict(color=MUTED, margin="0", fontSize="13px"),
                ),
            ],
            style=dict(borderBottom="1px solid #e6e6e6", paddingBottom="16px", marginBottom="22px"),
        ),
        html.Div(
            [
                dcc.Textarea(
                    id="sentence",
                    value=EXAMPLES[0],
                    style=dict(
                        width="100%",
                        height=70,
                        fontSize="16px",
                        padding="10px 12px",
                        borderRadius="8px",
                        border="1px solid #d6d6d6",
                        fontFamily="inherit",
                        resize="vertical",
                    ),
                ),
                html.Div(
                    [
                        dcc.Dropdown(
                            id="examples",
                            options=[{"label": e, "value": e} for e in EXAMPLES],
                            placeholder="Load an example sentence…",
                            style=dict(width="100%", fontSize="14px"),
                        ),
                        html.Button(
                            "Explain",
                            id="run",
                            n_clicks=0,
                            style=dict(
                                padding="10px 26px",
                                fontSize="15px",
                                fontWeight="600",
                                color="white",
                                background=INK,
                                border="none",
                                borderRadius="8px",
                                cursor="pointer",
                                whiteSpace="nowrap",
                            ),
                        ),
                    ],
                    style=dict(display="flex", gap="12px", marginTop="12px", alignItems="center"),
                ),
            ]
        ),
        html.Div(id="status", style=dict(marginTop="18px", minHeight="26px")),
        html.Div(
            [
                html.Div(id="graph-ig"),
                html.Div(id="graph-rollout"),
            ],
            style=dict(
                display="grid",
                gridTemplateColumns="repeat(auto-fit, minmax(320px, 1fr))",
                gap="10px",
                marginTop="8px",
            ),
        ),
        html.Div(id="graph-shap", style=dict(marginTop="6px")),
        html.Div(
            "Reading it: positive bars push the prediction toward positive sentiment, negative bars push it away. "
            "Integrated Gradients spreads mass over the sentiment-bearing words. Attention Rollout concentrates on "
            "[CLS] and [SEP], which carry no lexical content, so a high attention weight is not evidence of a "
            "reason. Kernel SHAP masks tokens one at a time and reports the marginal effect on the predicted class.",
            style=dict(marginTop="18px", color=MUTED, fontSize="13px", lineHeight="1.6"),
        ),
    ],
)


@app.callback(Output("sentence", "value"), Input("examples", "value"), State("sentence", "value"))
def load_example(example, current):
    return example or current


@app.callback(
    Output("status", "children"),
    Output("graph-ig", "children"),
    Output("graph-rollout", "children"),
    Output("graph-shap", "children"),
    Input("run", "n_clicks"),
    State("sentence", "value"),
    prevent_initial_call=False,
)
def run(_n, sentence):
    sentence = (sentence or "").strip()
    if not sentence:
        msg = empty_fig("Type a sentence, then press Explain.")
        return html.Div("Nothing to explain yet."), msg, msg, msg
    try:
        badge, color, meta, fig_ig, fig_rollout, fig_shap = explain(sentence)
    except Exception as exc:  # keep the page usable when a step fails
        return (
            html.Div(f"Something failed: {exc}", style=dict(color=COLOR_POS)),
            empty_fig("not computed"),
            empty_fig("not computed"),
            empty_fig("not computed"),
        )
    status = html.Div(
        [
            html.Span(
                badge,
                style=dict(
                    display="inline-block",
                    padding="4px 12px",
                    borderRadius="999px",
                    background=color,
                    color="white",
                    fontWeight="700",
                    fontSize="14px",
                    marginRight="12px",
                ),
            ),
            html.Span(meta, style=dict(color=MUTED, fontSize="13px")),
        ]
    )
    return status, dcc.Graph(figure=fig_ig, config={"displayModeBar": False}), dcc.Graph(
        figure=fig_rollout, config={"displayModeBar": False}
    ), dcc.Graph(figure=fig_shap, config={"displayModeBar": False})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
