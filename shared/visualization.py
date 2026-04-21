import numpy as np

from shared.runtime import tf


def pick_sentence_for_heatmap(sample_sentences):
    return max(sample_sentences, key=lambda s: len([tok for tok in s.strip().split() if tok]))


def plot_attention_heatmap(sentence, model, spa_vectorization, eng_vectorization, out_path):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        msg = (
            "Skipped heatmap generation: matplotlib is not installed in this runtime. "
            "Install matplotlib and rerun to generate attention_head0_heatmap.png."
        )
        warning_path = out_path.parent / "attention_heatmap_skipped.txt"
        
        with open(warning_path, "w", encoding="utf-8") as f:
            f.write(msg + "\n")
        print(msg)

        return

    source_encoded = spa_vectorization([sentence])
    encoder_layer = model.get_layer("transformer_encoder")
    dummy_decoder = eng_vectorization(["[start]"])[:, :-1]
    _ = model({"encoder_inputs": source_encoded, "decoder_inputs": dummy_decoder}, training=False)

    if getattr(encoder_layer.attention, "last_attention_weights", None) is None:
        raise RuntimeError("No attention weights found. Run a forward pass first.")

    weights = np.array(encoder_layer.attention.last_attention_weights[0, 0, :, :])
    vocab = spa_vectorization.get_vocabulary()
    token_ids = source_encoded[0].numpy() if hasattr(source_encoded[0], "numpy") else np.array(source_encoded[0])
    tokens = [vocab[int(t)] for t in token_ids if int(t) != 0]
    valid_len = len(tokens)

    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(weights[:valid_len, :valid_len], cmap="viridis")
    ax.set_xticks(range(valid_len))
    ax.set_yticks(range(valid_len))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_yticklabels(tokens)
    ax.set_xlabel("Key Tokens (Spanish)")
    ax.set_ylabel("Query Tokens (Spanish)")
    ax.set_title("Encoder Self-Attention Heatmap (Head 0)")
    plt.colorbar(im, label="Attention Weight")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
