from shared.runtime import keras, layers, tf


class CustomMultiHeadAttention(layers.Layer):
    def __init__(self, num_heads, key_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim

        if key_dim % num_heads != 0:
            raise ValueError(f"key_dim ({key_dim}) must be divisible by num_heads ({num_heads}).")

        self.head_dim = key_dim // num_heads
        self.supports_masking = True
        self.last_attention_weights = None
        self.q_proj = layers.Dense(key_dim)
        self.k_proj = layers.Dense(key_dim)
        self.v_proj = layers.Dense(key_dim)
        self.out_proj = layers.Dense(key_dim)

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, (0, 2, 1, 3))

    def _normalize_attention_mask(self, attention_mask, scores):
        mask = tf.cast(attention_mask, dtype=scores.dtype)
        mask_rank = mask.shape.rank

        if mask_rank == 2:
            mask = mask[:, None, None, :]
        elif mask_rank == 3:
            mask = mask[:, None, :, :]
        elif mask_rank != 4:
            raise ValueError("attention_mask must have rank 2, 3, or 4.")

        return mask

    def call(self, query, key, value, attention_mask=None, return_attention_scores=False):
        batch_size = tf.shape(query)[0]
        # project inputs into query, key, value and split by heads
        q = self.split_heads(self.q_proj(query), batch_size)
        k = self.split_heads(self.k_proj(key), batch_size)
        v = self.split_heads(self.v_proj(value), batch_size)

        # Compute self-attention proba
        scores = tf.matmul(q, tf.transpose(k, (0, 1, 3, 2)))
        scores = scores / tf.sqrt(tf.cast(self.head_dim, dtype=tf.float32))

        if attention_mask is not None:
            mask = self._normalize_attention_mask(attention_mask, scores)
            scores = scores + ((1.0 - mask) * -1e9)

        weights = tf.nn.softmax(scores, axis=-1)
        self.last_attention_weights = weights

        # merge per-head outputs to model shape
        attention_output = tf.matmul(weights, v)
        attention_output = tf.transpose(attention_output, (0, 2, 1, 3))
        concat_attention = tf.reshape(attention_output, (batch_size, -1, self.key_dim))
        output = self.out_proj(concat_attention)

        if return_attention_scores:
            return output, weights

        return output


# Compute for each token content and position embedding
class PositionalEmbedding(layers.Layer):
    # get token and position embeddings
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embeddings = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.position_embeddings = layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)

    # return sum of token and position embeddings
    def call(self, inputs):
        length = tf.shape(inputs)[-1]
        positions = tf.range(0, length, 1)
        return self.token_embeddings(inputs) + self.position_embeddings(positions)

    def compute_mask(self, inputs, mask=None):
        return inputs != 0


class _EncoderBase(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, attention_layer, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads
        self.attention = attention_layer
        # feed-forward network
        self.dense_proj = keras.Sequential(
            [layers.Dense(dense_dim, activation="relu"), layers.Dense(embed_dim)]
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        # Reshape mask for attention compat
        if mask is not None:
            padding_mask = tf.cast(mask[:, None, :], dtype=tf.float32)
        else:
            padding_mask = None

        # Compute self-attention
        attention_output = self.attention(
            query=inputs, value=inputs, key=inputs, attention_mask=padding_mask
        )
        proj_input = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)

        return self.layernorm_2(proj_input + proj_output)


# Keras multi-head attention encoder
class BaselineTransformerEncoder(_EncoderBase):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(
            embed_dim,
            dense_dim,
            num_heads,
            layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim),
            **kwargs,
        )


# Custom multi-head attention encoder
class CustomTransformerEncoder(_EncoderBase):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(
            embed_dim,
            dense_dim,
            num_heads,
            CustomMultiHeadAttention(num_heads=num_heads, key_dim=embed_dim),
            **kwargs,
        )


class TransformerDecoder(layers.Layer):
    def __init__(self, embed_dim, latent_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.attention_1 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name="self_attention")
        self.attention_2 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name="cross_attention")
        # feed-forward network
        self.dense_proj = keras.Sequential(
            [layers.Dense(latent_dim, activation="relu"), layers.Dense(embed_dim)],
            name="dense_proj",
        )
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.layernorm_3 = layers.LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        decoder_inputs, encoder_outputs = inputs
        # build causal and optional padding mask
        causal_mask = self.get_causal_attention_mask(decoder_inputs)
        decoder_padding_mask = mask[0] if isinstance(mask, (list, tuple)) and len(mask) > 0 else mask
        encoder_padding_mask = mask[1] if isinstance(mask, (list, tuple)) and len(mask) > 1 else None

        self_attention_mask = causal_mask
        if decoder_padding_mask is not None:
            decoder_key_mask = tf.cast(decoder_padding_mask[:, None, :], dtype=tf.bool)
            self_attention_mask = tf.logical_and(self_attention_mask, decoder_key_mask)

        cross_attention_mask = None
        if encoder_padding_mask is not None:
            cross_attention_mask = tf.cast(encoder_padding_mask[:, None, :], dtype=tf.bool)

        # decoder self-attention
        attn_output_1 = self.attention_1(
            query=decoder_inputs,
            value=decoder_inputs,
            key=decoder_inputs,
            attention_mask=self_attention_mask,
        )
        # residual + layernorm
        out_1 = self.layernorm_1(decoder_inputs + attn_output_1)
        # cross-attention: query from decoder, key/value from encoder
        attn_output_2 = self.attention_2(
            query=out_1,
            value=encoder_outputs,
            key=encoder_outputs,
            attention_mask=cross_attention_mask,
        )
        # residual + layernorm
        out_2 = self.layernorm_2(out_1 + attn_output_2)

        # return per-token ffn + final residual + norm
        return self.layernorm_3(out_2 + self.dense_proj(out_2))

    def get_causal_attention_mask(self, inputs):
        input_shape = tf.shape(inputs)
        batch_size = input_shape[0]
        seq_len = input_shape[1]
        i = tf.range(seq_len)[:, None]
        j = tf.range(seq_len)[None, :]
        mask = tf.cast(i >= j, dtype=tf.bool)
        mask = tf.expand_dims(mask, axis=0)

        return tf.broadcast_to(mask, [batch_size, seq_len, seq_len])


def build_transformer(encoder_layer_cls, sequence_length, vocab_size, embed_dim, latent_dim, num_heads, model_name):
    # define encoder input as int
    encoder_inputs = keras.Input(shape=(None,), dtype="int64", name="encoder_inputs")
    # get encoder positional embeddings
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(encoder_inputs)
    encoder_outputs = encoder_layer_cls(embed_dim, latent_dim, num_heads, name="transformer_encoder")(x)

    # define decoder inputs as int
    decoder_inputs = keras.Input(shape=(None,), dtype="int64", name="decoder_inputs")
    # decoder inputs are encoder outputs
    encoded_seq_inputs = keras.Input(shape=(None, embed_dim), name="decoder_state_inputs")
    # get decoder positional embeddings
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(decoder_inputs)
    x = TransformerDecoder(embed_dim, latent_dim, num_heads)([x, encoded_seq_inputs])
    x = layers.Dropout(0.5)(x)
    decoder_outputs = layers.Dense(vocab_size, activation="softmax")(x)
    decoder = keras.Model([decoder_inputs, encoded_seq_inputs], decoder_outputs, name="decoder")

    # get decoder outputs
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
    model.compile("rmsprop", loss=loss_fn, metrics=["accuracy"])

    return model


def decode_sequence(input_sentence, model, spa_vectorization, eng_vectorization, eng_index_lookup, max_len=20):
    tokenized_input_sentence = spa_vectorization([input_sentence])
    decoded_sentence = "[start]"

    for i in range(max_len):
        tokenized_target_sentence = eng_vectorization([decoded_sentence])[:, :-1]
        predictions = model(
            {"encoder_inputs": tokenized_input_sentence, "decoder_inputs": tokenized_target_sentence}
        )
        sampled_token_index = tf.argmax(predictions[0, i, :]).numpy().item(0)
        sampled_token = eng_index_lookup.get(sampled_token_index, "[UNK]")
        decoded_sentence += " " + sampled_token

        if sampled_token == "[end]":
            break

    return decoded_sentence
