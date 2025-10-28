# imports and basic setup

                                
import os, re, string, random, gc, math, sys, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import seaborn as sns
sns.set(style="whitegrid")

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, Dropout, Bidirectional, LSTM, GlobalMaxPool1D, Conv1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

                 
SEED = 1337
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

                         
KAGGLE_TRAIN = '/kaggle/input/nlp-getting-started/train.csv'
KAGGLE_TEST  = '/kaggle/input/nlp-getting-started/test.csv'
LOCAL_TRAIN  = 'train.csv'
LOCAL_TEST   = 'test.csv'

if os.path.exists(KAGGLE_TRAIN):
    TRAIN_PATH, TEST_PATH = KAGGLE_TRAIN, KAGGLE_TEST
elif os.path.exists(LOCAL_TRAIN):
    TRAIN_PATH, TEST_PATH = LOCAL_TRAIN, LOCAL_TEST
else:
    TRAIN_PATH, TEST_PATH = None, None
    print("WARNING: Could not find Kaggle or local data. Notebook will still render, but please add train/test CSVs.")


# detect data paths (kaggle/local)

                        
if TRAIN_PATH:
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)
    print(train.head())
    print("\ntrain shape:", train.shape, " test shape:", test.shape)

                 
    print("\nLabel distribution:\n", train['target'].value_counts())
    train['text_len'] = train['text'].str.len()
    print("\nText length stats:\n", train['text_len'].describe())

           
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    sns.countplot(x='target', data=train, ax=axes[0])
    axes[0].set_title('Class counts')

    axes[1].hist(train['text_len'], bins=40)
    axes[1].set_title('Tweet length distribution')
    plt.tight_layout()
    plt.show()
else:
    print("Data not available — skipping EDA plots. Upload or run on Kaggle to see figures.")


# load data and basic EDA (prints, plots)

                                                                                                               
URL_RE = r'https?://\S+|www\.\S+'
MENTION_RE = r'@\w+'
HASHTAG_RE = r'#'
PUNC_TABLE = str.maketrans('', '', string.punctuation)

def clean_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.lower()
    s = re.sub(URL_RE, ' ', s)
    s = re.sub(MENTION_RE, ' ', s)
    s = s.replace('&amp;', ' and ')
    s = s.replace('&lt;', '<').replace('&gt;', '>')
    s = s.replace(HASHTAG_RE, ' ')
    s = s.translate(PUNC_TABLE)
    s = re.sub(r'\d+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

if TRAIN_PATH:
    train['text_clean'] = train['text'].map(clean_text)
    test['text_clean']  = test['text'].map(clean_text)
    print(train[['text','text_clean']].head())


# define and apply text cleaner

                        
if TRAIN_PATH:
    X_text = train['text_clean']
    y = train['target'].astype(int)
    X_train_t, X_valid_t, y_train, y_valid = train_test_split(X_text, y, test_size=0.2, stratify=y, random_state=SEED)
    print(X_train_t.shape, X_valid_t.shape, y_train.shape, y_valid.shape)


# split train/validation

                                  
if TRAIN_PATH:
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=40000, min_df=2)
    X_train_vec = tfidf.fit_transform(X_train_t)
    X_valid_vec = tfidf.transform(X_valid_t)

    lr = LogisticRegression(max_iter=1000, n_jobs=None)
    lr.fit(X_train_vec, y_train)
    valid_pred_lr = lr.predict(X_valid_vec)

    print("TF-IDF+LR Validation report:")
    print(classification_report(y_valid, valid_pred_lr, digits=4))
    print("F1:", f1_score(y_valid, valid_pred_lr), "Acc:", accuracy_score(y_valid, valid_pred_lr))


# baseline: tf-idf + logistic regression

                        
MAX_VOCAB = 20000
MAX_LEN   = 50
EMB_DIM   = 128
LSTM_UNITS= 64
DROPOUT   = 0.3
BATCH     = 64
EPOCHS    = 8

if TRAIN_PATH:
    tok = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
    tok.fit_on_texts(train['text_clean'])

    X_train_seq = tok.texts_to_sequences(X_train_t)
    X_valid_seq = tok.texts_to_sequences(X_valid_t)
    X_train = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post', truncating='post')
    X_valid = pad_sequences(X_valid_seq, maxlen=MAX_LEN, padding='post', truncating='post')

    model = Sequential([
        Embedding(input_dim=MAX_VOCAB, output_dim=EMB_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
        GlobalMaxPool1D(),
        Dropout(DROPOUT),
        Dense(64, activation='relu'),
        Dropout(DROPOUT),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, verbose=1),
        ModelCheckpoint('bilstm_best.keras', save_best_only=True, monitor='val_loss', verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=EPOCHS, batch_size=BATCH, verbose=1, callbacks=callbacks
    )

              
    valid_pred_dl = (model.predict(X_valid) > 0.5).astype(int).ravel()
    print("BiLSTM Validation report:")
    print(classification_report(y_valid, valid_pred_dl, digits=4))
    print("F1:", f1_score(y_valid, valid_pred_dl), "Acc:", accuracy_score(y_valid, valid_pred_dl))

                          
    plt.figure(figsize=(6,4))
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Training curves')
    plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.tight_layout(); plt.show()


# deep model: tokenizer + bilstm, train and evaluate

def build_bilstm(max_vocab, max_len, emb_dim, lstm_units, dropout):
    model = Sequential([
        Embedding(input_dim=max_vocab, output_dim=emb_dim, input_length=max_len),
        Bidirectional(LSTM(lstm_units, return_sequences=True)),
        GlobalMaxPool1D(),
        Dropout(dropout),
        Dense(64, activation='relu'),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if TRAIN_PATH:
    param_grid = [
        {"EMB_DIM": 128, "LSTM_UNITS": 64},
        {"EMB_DIM": 128, "LSTM_UNITS": 96},
        {"EMB_DIM": 256, "LSTM_UNITS": 64},
    ]
    best_f1, best_params = -1, None

    X_train_full, X_valid_full, y_train_full, y_valid_full = X_train, X_valid, y_train, y_valid

    for p in param_grid:
        model_t = build_bilstm(MAX_VOCAB, MAX_LEN, p["EMB_DIM"], p["LSTM_UNITS"], DROPOUT)
        h = model_t.fit(
            X_train_full, y_train_full,
            validation_data=(X_valid_full, y_valid_full),
            epochs=3, batch_size=BATCH, verbose=0
        )
        valid_pred = (model_t.predict(X_valid_full) > 0.5).astype(int).ravel()
        f1 = f1_score(y_valid_full, valid_pred)
        print("Params:", p, "F1:", f1)
        if f1 > best_f1:
            best_f1, best_params = f1, p

    print("Best params:", best_params, "F1:", best_f1)


# tiny hyperparameter tuning loop

                                       
if TRAIN_PATH:
    results = []
    if 'valid_pred_lr' in globals():
        results.append(("TFIDF+LR", f1_score(y_valid, valid_pred_lr), accuracy_score(y_valid, valid_pred_lr)))
    if 'valid_pred_dl' in globals():
        results.append(("BiLSTM", f1_score(y_valid, valid_pred_dl), accuracy_score(y_valid, valid_pred_dl)))

    if results:
        df_res = pd.DataFrame(results, columns=["Model","F1","Accuracy"])
        print(df_res.sort_values("F1", ascending=False))
    else:
        print("No results computed (probably missing data).")


# compare results table

if TRAIN_PATH:
                                                                         
    use_bilstm = False
    try:
        f1_lr = f1_score(y_valid, valid_pred_lr) if 'valid_pred_lr' in globals() else -1
        f1_dl = f1_score(y_valid, valid_pred_dl) if 'valid_pred_dl' in globals() else -1
        use_bilstm = (f1_dl >= f1_lr)
    except Exception as e:
        print("Could not compare models:", e)

    if use_bilstm:
        tok_full = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
        tok_full.fit_on_texts(train['text_clean'])
        X_full = pad_sequences(tok_full.texts_to_sequences(train['text_clean']), maxlen=MAX_LEN)
        y_full = train['target'].astype(int).values
        X_test = pad_sequences(tok_full.texts_to_sequences(test['text_clean']), maxlen=MAX_LEN)

        model_final = build_bilstm(MAX_VOCAB, MAX_LEN, EMB_DIM, LSTM_UNITS, DROPOUT)
        model_final.fit(X_full, y_full, epochs=EPOCHS, batch_size=BATCH, verbose=1)
        test_pred = (model_final.predict(X_test) > 0.5).astype(int).ravel()
    else:
                  
        tfidf_full = TfidfVectorizer(ngram_range=(1,2), max_features=40000, min_df=2)
        X_full = tfidf_full.fit_transform(train['text_clean'])
        y_full  = train['target'].astype(int).values
        X_test  = tfidf_full.transform(test['text_clean'])

        lr_final = LogisticRegression(max_iter=1000)
        lr_final.fit(X_full, y_full)
        test_pred = lr_final.predict(X_test)

    sub = pd.DataFrame({"id": test["id"], "target": test_pred})
    sub_path = "submission.csv"
    sub.to_csv(sub_path, index=False)
    print("Wrote:", sub_path, "— upload to Kaggle for a score & screenshot.")
else:
    print("Data missing — cannot create submission.csv here.")
