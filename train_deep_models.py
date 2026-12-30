"""
Script to train and save all Phase 3 deep learning models (ANN, SimpleRNN, BiLSTM)
along with their TF-IDF vectorizer and Keras sequence tokenizer.
Usage: python train_deep_models.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization, Embedding,
    SpatialDropout1D, SimpleRNN, LSTM, Bidirectional, GlobalMaxPooling1D
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.makedirs("models", exist_ok=True)
data_path = os.path.join("data", "processed", "cleaned_news_corpus.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Cleaned corpus not found at {data_path}. Run Phase 1 pipeline first.")

df = pd.read_csv(data_path).dropna(subset=["clean_text", "label_encoded"]).reset_index(drop=True)
X_text = df["clean_text"].astype(str).values
y_all = df["label_encoded"].astype(int).values

X_train_txt, X_temp_txt, y_train, y_temp = train_test_split(
    X_text, y_all, test_size=0.30, random_state=SEED, stratify=y_all
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_temp_txt, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

# 1. ANN on TF-IDF
TFIDF_MAX_FEATURES = 8000
tfidf_vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), min_df=2)
X_train_tfidf = tfidf_vec.fit_transform(X_train_txt).toarray().astype("float32")
X_val_tfidf = tfidf_vec.transform(X_val_txt).toarray().astype("float32")
X_test_tfidf = tfidf_vec.transform(X_test_txt).toarray().astype("float32")
joblib.dump(tfidf_vec, os.path.join("models", "phase3_tfidf_vectorizer.joblib"))

ann = Sequential([
    Input(shape=(TFIDF_MAX_FEATURES,)),
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.4),
    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
], name="ANN_MLP")
ann.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
ann.fit(
    X_train_tfidf, y_train,
    validation_data=(X_val_tfidf, y_val),
    epochs=12, batch_size=64,
    callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
    verbose=1
)
ann.save(os.path.join("models", "ann_model.keras"))

# 2. Sequence preparation + Word2Vec init for RNN and BiLSTM
MAX_VOCAB = 15000
MAX_LEN = 200
EMBED_DIM = 100

tok = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tok.fit_on_texts(X_train_txt)
X_train_seq = pad_sequences(tok.texts_to_sequences(X_train_txt), maxlen=MAX_LEN, padding="post", truncating="post")
X_val_seq = pad_sequences(tok.texts_to_sequences(X_val_txt), maxlen=MAX_LEN, padding="post", truncating="post")
X_test_seq = pad_sequences(tok.texts_to_sequences(X_test_txt), maxlen=MAX_LEN, padding="post", truncating="post")
joblib.dump(tok, os.path.join("models", "phase3_tokenizer.joblib"))

w2v = Word2Vec([t.split() for t in X_train_txt], vector_size=EMBED_DIM, window=5, min_count=2, sg=1, epochs=5, workers=4, seed=SEED)
vocab_size = min(MAX_VOCAB, len(tok.word_index) + 1)
emb_matrix = np.random.normal(0, 0.05, size=(vocab_size, EMBED_DIM)).astype("float32")
emb_matrix[0] = 0.0
for w, idx in tok.word_index.items():
    if idx < vocab_size and w in w2v.wv:
        emb_matrix[idx] = w2v.wv[w]

# SimpleRNN
rnn = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(vocab_size, EMBED_DIM, weights=[emb_matrix], trainable=True),
    SpatialDropout1D(0.2),
    SimpleRNN(64, dropout=0.2, recurrent_dropout=0.1),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
], name="SimpleRNN")
rnn.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
rnn.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=12, batch_size=64,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ],
    verbose=1
)
rnn.save(os.path.join("models", "rnn_model.keras"))

# BiLSTM
lstm = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(vocab_size, EMBED_DIM, weights=[emb_matrix], trainable=True),
    SpatialDropout1D(0.25),
    Bidirectional(LSTM(64, return_sequences=True, dropout=0.2)),
    GlobalMaxPooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
], name="BiLSTM")
lstm.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
lstm.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=12, batch_size=64,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ],
    verbose=1
)
lstm.save(os.path.join("models", "lstm_model.keras"))

summary = []
for name, model, X_eval in [("ANN", ann, X_test_tfidf), ("SimpleRNN", rnn, X_test_seq), ("BiLSTM", lstm, X_test_seq)]:
    probs = model.predict(X_eval, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    summary.append({
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4)
    })

print(json.dumps(summary, indent=2))
