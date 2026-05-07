import pathlib
import random
import re
import string

from shared.runtime import keras, TextVectorization, tf_data, tf_strings


def _custom_standardization(input_string, strip_chars):
    lowercase = tf_strings.lower(input_string)
    return tf_strings.regex_replace(lowercase, "[%s]" % re.escape(strip_chars), "")


# Load raw parallel text
def load_text_pairs(dataset_dir: pathlib.Path):
    dataset_dir.mkdir(parents=True, exist_ok=True)
    text_file = keras.utils.get_file(
        fname="spa-eng.zip",
        origin="http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip",
        extract=True,
        cache_dir=str(dataset_dir),
        cache_subdir="",
    )
    _ = text_file
    text_file = dataset_dir / "spa-eng_extracted" / "spa-eng" / "spa.txt"

    with open(text_file, encoding="utf-8") as f:
        lines = f.read().split("\n")[:-1]

    text_pairs = []
    for line in lines:
        eng, spa = line.split("\t")
        eng = "[start] " + eng + " [end]"
        text_pairs.append((spa, eng))
    return text_pairs


# Shuffle and split dataset to make train/val/test pairs
def split_pairs(text_pairs, seed=42):
    rng = random.Random(seed)
    pairs = list(text_pairs)
    rng.shuffle(pairs)
    num_val_samples = int(0.15 * len(pairs))
    num_train_samples = len(pairs) - 2 * num_val_samples
    train_pairs = pairs[:num_train_samples]
    val_pairs = pairs[num_train_samples : num_train_samples + num_val_samples]
    test_pairs = pairs[num_train_samples + num_val_samples :]
    return train_pairs, val_pairs, test_pairs


# Build text vectorizers
def build_vectorizers(train_pairs, vocab_size, sequence_length):
    # cleanup
    strip_chars = string.punctuation + "¿"
    strip_chars = strip_chars.replace("[", "").replace("]", "")

    # target/decoder
    eng_vectorization = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=sequence_length + 1,
        standardize=lambda s: _custom_standardization(s, strip_chars),
    )
    # source/encoder
    spa_vectorization = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize=lambda s: _custom_standardization(s, strip_chars),
    )

    train_eng_texts = [pair[1] for pair in train_pairs]
    train_spa_texts = [pair[0] for pair in train_pairs]
    # build vocab mapping token-> index
    eng_vectorization.adapt(train_eng_texts)
    spa_vectorization.adapt(train_spa_texts)

    return eng_vectorization, spa_vectorization


def build_datasets(train_pairs, val_pairs, eng_vectorization, spa_vectorization, batch_size):
    # Call text vectorizers to convert each word to index and each sentence to an index sequence
    def format_dataset(eng, spa):
        eng = eng_vectorization(eng)
        spa = spa_vectorization(spa)
        
        return (
            {"encoder_inputs": spa, "decoder_inputs": eng[:, :-1]},
            eng[:, 1:],
        )

    # batching datasets
    def make_dataset(pairs):
        spa_texts, eng_texts = zip(*pairs)
        dataset = tf_data.Dataset.from_tensor_slices((list(eng_texts), list(spa_texts)))
        dataset = dataset.batch(batch_size)
        dataset = dataset.map(format_dataset)

        return dataset.cache().shuffle(2048).prefetch(16)

    return make_dataset(train_pairs), make_dataset(val_pairs)
