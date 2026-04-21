#!/usr/bin/env python
# coding: utf-8

# In[43]:


# We set the backend to TensorFlow. The code works with
# both `tensorflow` and `torch`. It does not work with JAX
# due to the behavior of `jax.numpy.tile` in a jit scope
# (used in `TransformerDecoder.get_causal_attention_mask()`:
# `tile` in JAX does not support a dynamic `reps` argument.
# You can make the code work in JAX by wrapping the
# inside of the `get_causal_attention_mask` method in
# a decorator to prevent jit compilation:
# `with jax.ensure_compile_time_eval():`.
import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import pathlib
import random
import string
import re
import numpy as np
import json
import argparse
from datetime import datetime
import re as py_re

import tensorflow as tf
tf_data = tf.data
tf_strings = tf.strings

try:
    import keras
    from keras import layers
    from keras.layers import TextVectorization
    from keras import ops
except Exception:
    keras = tf.keras
    layers = tf.keras.layers
    TextVectorization = tf.keras.layers.TextVectorization

    class _TfOps:
        @staticmethod
        def shape(x):
            return tf.shape(x)

        @staticmethod
        def reshape(x, shape):
            return tf.reshape(x, shape)

        @staticmethod
        def transpose(x, perm):
            return tf.transpose(x, perm=perm)

        @staticmethod
        def matmul(a, b):
            return tf.matmul(a, b)

        @staticmethod
        def cast(x, dtype):
            return tf.cast(x, dtype=dtype)

        @staticmethod
        def sqrt(x):
            return tf.sqrt(x)

        @staticmethod
        def softmax(x, axis=-1):
            return tf.nn.softmax(x, axis=axis)

        @staticmethod
        def arange(start, stop=None, step=1):
            if stop is None:
                return tf.range(start)
            return tf.range(start, stop, step)

        @staticmethod
        def not_equal(a, b):
            return tf.not_equal(a, b)

        @staticmethod
        def convert_to_numpy(x):
            if hasattr(x, "numpy"):
                return x.numpy()
            return np.array(x)

        @staticmethod
        def argmax(x, axis=None):
            return tf.argmax(x, axis=axis)

    ops = _TfOps()

# Reproducibility for Task 0 vs Task 1 comparisons.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
try:
    keras.utils.set_random_seed(SEED)
except Exception:
    pass


dataset_dir = pathlib.Path(__file__).resolve().parent / "dataset"
dataset_dir.mkdir(parents=True, exist_ok=True)

text_file = keras.utils.get_file(
    fname="spa-eng.zip",
    origin="http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip",
    extract=True,
    cache_dir=str(dataset_dir),
    cache_subdir="",
)
text_file = dataset_dir / "spa-eng_extracted" / "spa-eng" / "spa.txt"


# In[45]:


with open(text_file, encoding='utf-8') as f:
    lines = f.read().split("\n")[:-1]
text_pairs = []
for line in lines:
    eng, spa = line.split("\t")
    eng = "[start] " + eng + " [end]"
    text_pairs.append((spa, eng))


# In[46]:


for _ in range(5):
    print(random.choice(text_pairs))


# In[47]:


random.shuffle(text_pairs)
num_val_samples = int(0.15 * len(text_pairs))
num_train_samples = len(text_pairs) - 2 * num_val_samples
train_pairs = text_pairs[:num_train_samples]
val_pairs = text_pairs[num_train_samples : num_train_samples + num_val_samples]
test_pairs = text_pairs[num_train_samples + num_val_samples :]

print(f"{len(text_pairs)} total pairs")
print(f"{len(train_pairs)} training pairs")
print(f"{len(val_pairs)} validation pairs")
print(f"{len(test_pairs)} test pairs")


# In[48]:


strip_chars = string.punctuation + "¿"
strip_chars = strip_chars.replace("[", "")
strip_chars = strip_chars.replace("]", "")

vocab_size = 15000
sequence_length = 20
batch_size = 64


def custom_standardization(input_string):
    lowercase = tf_strings.lower(input_string)
    return tf_strings.regex_replace(lowercase, "[%s]" % re.escape(strip_chars), "")


eng_vectorization = TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length + 1,
    standardize=custom_standardization,
)
spa_vectorization = TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length,
    standardize=custom_standardization,
)
train_eng_texts = [pair[1] for pair in train_pairs]
train_spa_texts = [pair[0] for pair in train_pairs]
eng_vectorization.adapt(train_eng_texts)
spa_vectorization.adapt(train_spa_texts)


# In[49]:


def format_dataset(eng, spa):
    eng = eng_vectorization(eng)
    spa = spa_vectorization(spa)
    return (
        {
            "encoder_inputs": spa,
            "decoder_inputs": eng[:, :-1],
        },
        eng[:, 1:],
    )


def make_dataset(pairs):
    spa_texts, eng_texts = zip(*pairs)
    eng_texts = list(eng_texts)
    spa_texts = list(spa_texts)
    dataset = tf_data.Dataset.from_tensor_slices((eng_texts, spa_texts))
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(format_dataset)
    return dataset.cache().shuffle(2048).prefetch(16)


train_ds = make_dataset(train_pairs)
val_ds = make_dataset(val_pairs)


# In[50]:


for inputs, targets in train_ds.take(1):
    print(f'inputs["encoder_inputs"].shape: {inputs["encoder_inputs"].shape}')
    print(f'inputs["decoder_inputs"].shape: {inputs["decoder_inputs"].shape}')
    print(f"targets.shape: {targets.shape}")


# In[57]:


class CustomMultiHeadAttention(layers.Layer):
    def __init__(self, num_heads, key_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim

        if key_dim % num_heads != 0:
            raise ValueError(
                f"key_dim ({key_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.head_dim = key_dim // num_heads
        self.supports_masking = True
        self.last_attention_weights = None

        # linear layers for projecting Query, Key, and Value
        self.q_proj = layers.Dense(key_dim)
        self.k_proj = layers.Dense(key_dim)
        self.v_proj = layers.Dense(key_dim)
        # final output projection layer
        self.out_proj = layers.Dense(key_dim)

    def split_heads(self, x, batch_size):
        # split dimension: (batch, seq_len, num_heads, head_dim)
        x = ops.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        # transpose dimension: (batch, num_heads, seq_len, head_dim)
        return ops.transpose(x, (0, 2, 1, 3))

    def _normalize_attention_mask(self, attention_mask, scores):
        mask = ops.cast(attention_mask, dtype=scores.dtype)
        mask_rank = mask.shape.rank

        if mask_rank == 2:
            mask = mask[:, None, None, :]
        elif mask_rank == 3:
            mask = mask[:, None, :, :]
        elif mask_rank != 4:
            raise ValueError(
                "attention_mask must have rank 2, 3, or 4 for CustomMultiHeadAttention."
            )
        return mask

    def call(
        self,
        query,
        key,
        value,
        attention_mask=None,
        return_attention_scores=False,
    ):
        batch_size = ops.shape(query)[0]
        
        # 1. project inputs into Q, K, and V spaces
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # 2. reshape into multiple heads for parallel attention
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)

        # scaled dot-product attention
        # calculate raw scores (attention Logits): (batch, num_heads, seq_len_q, seq_len_k)
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2)))
        # scale scores by the square root of head_dim to prevent gradient vanishing
        dk = ops.cast(self.head_dim, dtype="float32")
        scores = scores / ops.sqrt(dk)

        # apply padding mask
        if attention_mask is not None:
            # reshape mask to be compatible for broadcasting with scores
            mask = self._normalize_attention_mask(attention_mask, scores)
            # add large negative value to padding positions to effectively zero them out after softmax
            scores = scores + ((1.0 - mask) * -1e9)

        # normalize scores using softmax to get attention weights
        weights = ops.softmax(scores, axis=-1)
        self.last_attention_weights = weights

        # apply attention weights to Values (V)
        attention_output = ops.matmul(weights, v)

        # concatenate heads and project back to original embedding dimension
        # transpose back to (batch, seq_len, num_heads, head_dim)
        attention_output = ops.transpose(attention_output, (0, 2, 1, 3))
        concat_attention = ops.reshape(attention_output, (batch_size, -1, self.key_dim))
        
        # linear projection
        output = self.out_proj(concat_attention)
        if return_attention_scores:
            return output, weights
        return output

    def compute_mask(self, inputs, mask=None):
        # Propagate query mask downstream.
        if isinstance(mask, (list, tuple)) and len(mask) > 0:
            return mask[0]
        return mask


class BaselineTransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.dense_proj = keras.Sequential(
            [
                layers.Dense(dense_dim, activation="relu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.supports_masking = True

   
    def call(self, inputs, mask=None):
        if mask is not None:
            padding_mask = ops.cast(mask[:, None, :], dtype="int32")
        else:
            padding_mask = None

        attention_output = self.attention(
            query=inputs, value=inputs, key=inputs, attention_mask=padding_mask
        )
        proj_input = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "embed_dim": self.embed_dim,
                "dense_dim": self.dense_dim,
                "num_heads": self.num_heads,
            }
        )
        return config


class CustomTransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads
        self.attention = CustomMultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.dense_proj = keras.Sequential(
            [
                layers.Dense(dense_dim, activation="relu"),
                layers.Dense(embed_dim),
            ]
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        if mask is not None:
            # (batch, seq_len) -> (batch, 1, seq_len)
            padding_mask = ops.cast(mask[:, None, :], dtype="float32")
        else:
            padding_mask = None

        attention_output = self.attention(
            query=inputs,
            value=inputs,
            key=inputs,
            attention_mask=padding_mask,
        )
        proj_input = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "embed_dim": self.embed_dim,
                "dense_dim": self.dense_dim,
                "num_heads": self.num_heads,
            }
        )
        return config


class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embeddings = layers.Embedding(
            input_dim=vocab_size, output_dim=embed_dim
        )
        self.position_embeddings = layers.Embedding(
            input_dim=sequence_length, output_dim=embed_dim
        )
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def call(self, inputs):
        length = ops.shape(inputs)[-1]
        positions = ops.arange(0, length, 1)
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions

    def compute_mask(self, inputs, mask=None):
        return ops.not_equal(inputs, 0)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "sequence_length": self.sequence_length,
                "vocab_size": self.vocab_size,
                "embed_dim": self.embed_dim,
            }
        )
        return config


class TransformerDecoder(layers.Layer):
    def __init__(self, embed_dim, latent_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.supports_masking = True

        self.attention_1 = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim,
            name="self_attention",
        )
        self.attention_2 = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim,
            name="cross_attention",
        )
        self.dense_proj = keras.Sequential(
            [
                layers.Dense(latent_dim, activation="relu"),
                layers.Dense(embed_dim),
            ],
            name="dense_proj",
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.layernorm_3 = layers.LayerNormalization()

    def build(self, input_shape):
        # input_shape should be [decoder_shape, encoder_shape]
        decoder_shape = input_shape[0]
        encoder_shape = input_shape[1]

        self.attention_1.build(decoder_shape, decoder_shape, decoder_shape)
        self.attention_2.build(decoder_shape, encoder_shape, encoder_shape)
        self.dense_proj.build(decoder_shape)
        self.layernorm_1.build(decoder_shape)
        self.layernorm_2.build(decoder_shape)
        self.layernorm_3.build(decoder_shape)

        super().build(input_shape)

    def call(self, inputs, mask=None):
        decoder_inputs = inputs[0]
        encoder_outputs = inputs[1]

        causal_mask = self.get_causal_attention_mask(decoder_inputs)

        decoder_padding_mask = None
        encoder_padding_mask = None

        if mask is not None:
            if isinstance(mask, (list, tuple)):
                if len(mask) > 0:
                    decoder_padding_mask = mask[0]
                if len(mask) > 1:
                    encoder_padding_mask = mask[1]
            else:
                decoder_padding_mask = mask

        attn_output_1 = self.attention_1(
            query=decoder_inputs,
            value=decoder_inputs,
            key=decoder_inputs,
            attention_mask=causal_mask,
            query_mask=decoder_padding_mask,
            value_mask=decoder_padding_mask,
            key_mask=decoder_padding_mask,
        )
        out_1 = self.layernorm_1(decoder_inputs + attn_output_1)

        attn_output_2 = self.attention_2(
            query=out_1,
            value=encoder_outputs,
            key=encoder_outputs,
            query_mask=decoder_padding_mask,
            value_mask=encoder_padding_mask,
            key_mask=encoder_padding_mask,
        )
        out_2 = self.layernorm_2(out_1 + attn_output_2)

        proj_output = self.dense_proj(out_2)
        return self.layernorm_3(out_2 + proj_output)

    def get_causal_attention_mask(self, inputs):
        import tensorflow as tf

        input_shape = tf.shape(inputs)
        batch_size = input_shape[0]
        seq_len = input_shape[1]

        i = tf.range(seq_len)[:, None]
        j = tf.range(seq_len)[None, :]
        mask = tf.cast(i >= j, dtype=tf.bool)

        mask = tf.expand_dims(mask, axis=0)
        mask = tf.broadcast_to(mask, [batch_size, seq_len, seq_len])
        return mask

    def compute_output_shape(self, input_shape):
        return input_shape[0]

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "embed_dim": self.embed_dim,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
            }
        )
        return config



# In[58]:


embed_dim = 256
latent_dim = 2048
num_heads = 8

def build_transformer(encoder_layer_cls, model_name):
    encoder_inputs = keras.Input(shape=(None,), dtype="int64", name="encoder_inputs")
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(encoder_inputs)
    encoder_outputs = encoder_layer_cls(
        embed_dim, latent_dim, num_heads, name="transformer_encoder"
    )(x)

    decoder_inputs = keras.Input(shape=(None,), dtype="int64", name="decoder_inputs")
    encoded_seq_inputs = keras.Input(shape=(None, embed_dim), name="decoder_state_inputs")

    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(decoder_inputs)
    x = TransformerDecoder(embed_dim, latent_dim, num_heads)([x, encoded_seq_inputs])
    x = layers.Dropout(0.5)(x)
    decoder_outputs = layers.Dense(vocab_size, activation="softmax")(x)

    decoder = keras.Model(
        [decoder_inputs, encoded_seq_inputs],
        decoder_outputs,
        name="decoder",
    )

    final_decoder_outputs = decoder([decoder_inputs, encoder_outputs])

    model = keras.Model(
        {"encoder_inputs": encoder_inputs, "decoder_inputs": decoder_inputs},
        final_decoder_outputs,
        name=model_name,
    )
    try:
        loss_fn = keras.losses.SparseCategoricalCrossentropy(ignore_class=0)
    except TypeError:
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
    model.compile(
        "rmsprop",
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


eng_vocab = eng_vectorization.get_vocabulary()
eng_index_lookup = dict(zip(range(len(eng_vocab)), eng_vocab))
max_decoded_sentence_length = 20


def decode_sequence(input_sentence, model):
    tokenized_input_sentence = spa_vectorization([input_sentence])
    decoded_sentence = "[start]"
    for i in range(max_decoded_sentence_length):
        tokenized_target_sentence = eng_vectorization([decoded_sentence])[:, :-1]

        predictions = model(
            {
                "encoder_inputs": tokenized_input_sentence,
                "decoder_inputs": tokenized_target_sentence,
            }
        )

        # ops.argmax(predictions[0, i, :]) is not a concrete value for jax here
        sampled_token_index = ops.convert_to_numpy(
            ops.argmax(predictions[0, i, :])
        ).item(0)
        sampled_token = eng_index_lookup[sampled_token_index]
        decoded_sentence += " " + sampled_token

        if sampled_token == "[end]":
            break
    return decoded_sentence


def train_and_collect_results(model, model_label, epochs, sample_sentences, run_dir):
    print(f"\n===== {model_label.upper()} EXPERIMENT =====")
    model.summary()

    artifacts_dir = run_dir / "artifacts"
    checkpoints_dir = run_dir / "checkpoints" / model_label
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    result_path = artifacts_dir / f"{model_label}_result.json"
    state_path = artifacts_dir / f"{model_label}_state.json"

    def find_latest_checkpoint(path):
        latest_epoch = 0
        latest_path = None
        for ckpt in path.glob("checkpoint_epoch_*.weights.h5"):
            match = py_re.search(r"checkpoint_epoch_(\d+)\.weights\.h5$", ckpt.name)
            if not match:
                continue
            epoch = int(match.group(1))
            if epoch > latest_epoch:
                latest_epoch = epoch
                latest_path = ckpt
        return latest_path, latest_epoch

    model_state = {}
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            model_state = json.load(f)

    latest_ckpt, latest_epoch = find_latest_checkpoint(checkpoints_dir)
    if latest_ckpt is not None:
        model.load_weights(str(latest_ckpt))
        print(f"Loaded checkpoint for {model_label}: {latest_ckpt} (epoch {latest_epoch})")

    def collect_result_from_model():
        eval_values = model.evaluate(val_ds, verbose=0)
        if not isinstance(eval_values, (list, tuple)):
            eval_values = [eval_values]
        metric_names = list(model.metrics_names)
        metric_map = {name: float(val) for name, val in zip(metric_names, eval_values)}
        final_metrics = {
            "loss": float(metric_map.get("loss", 0.0)),
            "accuracy": float(metric_map.get("compile_metrics", metric_map.get("accuracy", 0.0))),
            "val_loss": float(metric_map.get("loss", 0.0)),
            "val_accuracy": float(metric_map.get("compile_metrics", metric_map.get("accuracy", 0.0))),
        }
        samples = []
        for sentence in sample_sentences:
            translated = decode_sequence(sentence, model)
            samples.append({"input_spanish": sentence, "predicted_english": translated})
        return {"model": model_label, "final_metrics": final_metrics, "samples": samples}

    if (
        model_state.get("completed", False)
        and int(model_state.get("last_epoch", 0)) >= epochs
    ):
        print(f"Skipping {model_label}: already completed up to epoch {model_state.get('last_epoch')}.")
        if result_path.exists():
            with open(result_path, "r", encoding="utf-8") as f:
                return json.load(f)
        result = collect_result_from_model()
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result

    tb_dir = run_dir / "logs" / model_label
    tb_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.TensorBoard(log_dir=str(tb_dir), update_freq="epoch"),
        keras.callbacks.CSVLogger(
            str(run_dir / "artifacts" / f"{model_label}_history.csv"),
            append=latest_epoch > 0,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoints_dir / "checkpoint_epoch_{epoch:03d}.weights.h5"),
            save_weights_only=True,
            save_freq="epoch",
        ),
    ]
    if latest_epoch >= epochs:
        print(f"Skipping training for {model_label}: checkpoint epoch {latest_epoch} already >= target epochs {epochs}.")
        if result_path.exists():
            with open(result_path, "r", encoding="utf-8") as f:
                return json.load(f)
        result = collect_result_from_model()
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result

    history = model.fit(
        train_ds,
        epochs=epochs,
        initial_epoch=latest_epoch,
        validation_data=val_ds,
        callbacks=callbacks,
    )
    final_metrics = {
        "loss": float(history.history["loss"][-1]),
        "accuracy": float(history.history["accuracy"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
    }

    samples = []
    for sentence in sample_sentences:
        translated = decode_sequence(sentence, model)
        samples.append({"input_spanish": sentence, "predicted_english": translated})
        print(f"{sentence} = {translated}")

    result = {"model": model_label, "final_metrics": final_metrics, "samples": samples}
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "completed": True,
                "last_epoch": epochs,
                "updated_at_utc": datetime.utcnow().isoformat() + "Z",
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return result


def get_source_tokens_from_vectorized_ids(vectorized_ids):
    vocab = spa_vectorization.get_vocabulary()
    tokens = []
    for token_id in vectorized_ids:
        if token_id == 0:
            continue
        tokens.append(vocab[int(token_id)])
    return tokens


def plot_attention_heatmap(sentence, model, out_path):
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
        print(f"Wrote skip note: {warning_path}")
        return

    print(f"\nGenerating attention heatmap for sentence: {sentence}")
    source_encoded = spa_vectorization([sentence])
    encoder_layer = model.get_layer("transformer_encoder")
    # Trigger a full forward pass to populate encoder attention weights without
    # relying on fragile autogenerated embedding layer names.
    dummy_decoder = eng_vectorization(["[start]"])[:, :-1]
    _ = model(
        {
            "encoder_inputs": source_encoded,
            "decoder_inputs": dummy_decoder,
        },
        training=False,
    )

    if getattr(encoder_layer.attention, "last_attention_weights", None) is None:
        raise RuntimeError("No attention weights found. Run a forward pass first.")

    weights = encoder_layer.attention.last_attention_weights[0, 0, :, :]
    weights = np.array(weights)

    token_ids = ops.convert_to_numpy(source_encoded[0])
    tokens = get_source_tokens_from_vectorized_ids(token_ids)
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
    print(f"Heatmap generated: {out_path}")


def write_comparison_report(results, output_path):
    baseline = next((x for x in results if x["model"] == "task0_baseline"), None)
    custom = next((x for x in results if x["model"] == "task1_custom_mha"), None)

    lines = []
    lines.append("# Assignment 2 Task 0/1 Results")
    lines.append("")
    for result in results:
        lines.append(f"## {result['model']}")
        lines.append("")
        metrics = result["final_metrics"]
        lines.append(f"- loss: {metrics['loss']:.4f}")
        lines.append(f"- accuracy: {metrics['accuracy']:.4f}")
        lines.append(f"- val_loss: {metrics['val_loss']:.4f}")
        lines.append(f"- val_accuracy: {metrics['val_accuracy']:.4f}")
        lines.append("")
        lines.append("### Sample translations")
        lines.append("")
        for sample in result["samples"]:
            lines.append(f"- Spanish: {sample['input_spanish']}")
            lines.append(f"- Predicted English: {sample['predicted_english']}")
        lines.append("")

    if baseline is not None and custom is not None:
        b = baseline["final_metrics"]
        c = custom["final_metrics"]
        lines.append("## Task 0 vs Task 1 Comparison")
        lines.append("")
        lines.append(
            f"- Delta val_accuracy (custom - baseline): {c['val_accuracy'] - b['val_accuracy']:.4f}"
        )
        lines.append(
            f"- Delta val_loss (custom - baseline): {c['val_loss'] - b['val_loss']:.4f}"
        )
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser(description="Assignment 2 translation experiments")
    parser.add_argument("--run-id", default=None, help="Unique run identifier")
    parser.add_argument("--epochs", type=int, default=int(os.getenv("EPOCHS", "1")))
    parser.add_argument("--sample-count", type=int, default=int(os.getenv("SAMPLE_COUNT", "5")))
    parser.add_argument(
        "--results-root",
        default=str(pathlib.Path(__file__).parent / "results"),
        help="Directory where all run folders are stored",
    )
    return parser.parse_args()


def ensure_run_dir(results_root, run_id):
    root = pathlib.Path(results_root)
    root.mkdir(parents=True, exist_ok=True)

    def parse_run_id(run_name):
        return run_name.replace("run_", "", 1)

    if run_id is None:
        run_dirs = sorted(
            [p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        resumed_dir = None
        for candidate in run_dirs:
            status_path = candidate / "artifacts" / "run_status.json"
            if status_path.exists():
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                if status_data.get("status") == "completed":
                    continue
            resumed_dir = candidate
            break

        if resumed_dir is not None:
            run_id = parse_run_id(resumed_dir.name)
            run_dir = resumed_dir
            (run_dir / "logs").mkdir(parents=True, exist_ok=True)
            (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            return run_dir, run_id

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"run_{run_id}"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir, run_id


def write_run_metadata(run_dir, args, sample_sentences):
    metadata = {
        "seed": SEED,
        "epochs": args.epochs,
        "sample_count": args.sample_count,
        "batch_size": batch_size,
        "vocab_size": vocab_size,
        "sequence_length": sequence_length,
        "run_id": args.run_id,
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "sample_sentences": sample_sentences,
        "device_note": "CPU unless CUDA is available in TensorFlow runtime",
    }
    out_path = run_dir / "artifacts" / "run_config.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

def write_run_status(run_dir, status, note=None):
    status_path = run_dir / "artifacts" / "run_status.json"
    payload = {
        "status": status,
        "updated_at_utc": datetime.utcnow().isoformat() + "Z",
    }
    if note:
        payload["note"] = note
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def get_or_create_sample_sentences(run_dir, sample_count):
    cfg_path = run_dir / "artifacts" / "run_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        existing = cfg.get("sample_sentences")
        if isinstance(existing, list) and len(existing) > 0:
            return existing

    rng = random.Random(SEED)
    test_spa_texts = [pair[0] for pair in test_pairs]
    return rng.sample(test_spa_texts, sample_count)


def main():
    args = parse_args()
    run_dir, resolved_run_id = ensure_run_dir(args.results_root, args.run_id)
    args.run_id = resolved_run_id

    sample_sentences = get_or_create_sample_sentences(run_dir, args.sample_count)
    write_run_metadata(run_dir, args, sample_sentences)
    write_run_status(run_dir, "running")
    try:
        print(f"\nRun directory: {run_dir}")
        all_results = []

        baseline_model = build_transformer(BaselineTransformerEncoder, "transformer_task0_baseline")
        baseline_result = train_and_collect_results(
            baseline_model, "task0_baseline", args.epochs, sample_sentences, run_dir
        )
        all_results.append(baseline_result)

        custom_model = build_transformer(CustomTransformerEncoder, "transformer_task1_custom")
        custom_result = train_and_collect_results(
            custom_model, "task1_custom_mha", args.epochs, sample_sentences, run_dir
        )
        all_results.append(custom_result)

        report_path = run_dir / "artifacts" / "task0_task1_results.md"
        json_path = run_dir / "artifacts" / "task0_task1_results.json"
        write_comparison_report(all_results, report_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        print(f"\nSaved comparison report to: {report_path}")
        print(f"Saved raw results to: {json_path}")

        heatmap_path = run_dir / "artifacts" / "attention_head0_heatmap.png"
        plot_attention_heatmap(sample_sentences[0], custom_model, heatmap_path)
        print(f"TensorBoard logs root: {run_dir / 'logs'}")
        write_run_status(run_dir, "completed")
    except Exception as exc:
        write_run_status(run_dir, "failed", note=str(exc))
        raise


if __name__ == "__main__":
    main()
# %%

