# Assignment 2 — Spanish–English Transformer

The goal of our work is to compare a baseline encoder with a custom multi-head self-attention in the encoder, on the spa–eng parallel dataset, plus a short attention visualization for the custom model.

---

## Setup

- **Vocabulary:** 15k tokens per language (separate English and Spanish vectorizers).
- **Sequence length:** 20 tokens; **batch size:** 64.
- **Model width:** embedding dimension 256; feed-forward (“latent”) dimension 2048; **8 heads** with `key_dim` equal to the embedding dimension.
- **Optimization:** RMSprop; **loss:** categorical cross-entropy with masking.
- **Reproducibility:** random seed 42 for the data split; the same held-out Spanish sample sentences are fixed for each run and stored with the run metadata.

---

## Methods

**Task 0 — Baseline:** Standard transformer-style encoder block: `MultiHeadAttention` → residual + layer norm → dense FFN → residual + layer norm (`BaselineTransformerEncoder`).

**Task 1 — Custom encoder:** `CustomMultiHeadAttention` implements linear projections \(Q,K,V\), head split, scaled dot-product scores, softmax weights, merge, and output projection. Padding is applied via an `attention_mask` derived from the layer mask (same interface as the baseline path). The rest of the encoder block matches the baseline (FFN, norms).

**Task 2 — Visualization:** After training the custom model, the longest Spanish sentence among the held-out samples is encoded and **encoder** self-attention weights for **head 0** are rendered as a square heatmap (query position vs key position, same vocabulary on both axes).

---

## Results

Metrics below are from the comparison summary of one 30-epoch training run on the GPU compute server (same hyperparameters as above).

| Model | Val accuracy | Val loss |
|-------|--------------|----------|
| Task 0 baseline | **0.6272** | 2.2563 |
| Task 1 custom MHA | **0.6272** | 2.2265 |

Validation accuracy is identical. Custom MHA shows a small validation loss improvement (~0.03). Training accuracy/loss differ slightly between the two models but do not change the validation ranking in this run.

**Qualitative samples** (same inputs; excerpts): both models handle short, common phrases well (e.g. “Veníos.” → “come over”). Longer or rarer phrases remain error-prone (e.g. mistranslations around “barrios bajos” / Mexico). The custom model’s decoding on one Tom sentence is closer to “a stupid idea” than the baseline’s repetitive “stupid to stupid”, but other lines show that **neither model is uniformly better** on the fixed five test snippets.

### Figures

**Encoder self-attention, head 0 (same 30-epoch full run as the table above):**

![Encoder self-attention heatmap, head 0, full run](figures/encoder_attention_head0_full_run.png)

---

## Discussion

The two models reach the **same validation accuracy** because they share the same data, model capacity (depth and width), optimization recipe, and greedy decoding procedure. The custom attention block implements the same scaled dot-product scoring and padding mask behaviour as the library multi-head layer, so neither variant has a strong structural edge that would be expected to move top-1 token accuracy on this validation set.

**Heatmap:** For the **30-epoch** custom model, the chosen sentence is the longest held-out Spanish line in that run (“Tom admitió que había sido una idea tonta.” after the same text normalization as training). In **head 0**, many query positions assign **high mass to the key token *admitió***: the column under that verb is bright, with an especially strong link from the query position for *que* to the key position for *admitió*. There are also **clear mid-level** links from *había* to *admitió* and from *una* to *admitió*, so the auxiliary and the article still lean on the main verb rather than only on local neighbours. Columns for several other content words stay comparatively dark, so this head behaves more like a **verb-centric hub** than a clean diagonal “self” pattern.
