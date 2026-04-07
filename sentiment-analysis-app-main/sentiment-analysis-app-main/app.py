import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re
import nltk
import time
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline

# --- Streamlit Config ---
st.set_page_config(layout="wide", page_title="Political Tweet Sentiment Analysis", page_icon="📊")
st.title("📊 Sentiment Analysis of Political Tweets (Optimized)")
st.markdown("Fast local version using **BERT**, **Logistic Regression**, and **Naive Bayes** models.")

# --- Cache NLTK Data (only non-punkt resources) ---
@st.cache_resource
def load_nltk_minimal():
    # we avoid downloading 'punkt' to not rely on Punkt tokenizer.
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')

load_nltk_minimal()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# --- Precompile Regex for Speed ---
url_re = re.compile(r'http\S+|www\S+|https\S+')
mention_re = re.compile(r'@\w+|#')
nonalpha_re = re.compile(r'[^A-Za-z\s]')
token_re = re.compile(r'\b\w+\b')  # simple word tokenizer (avoids NLTK punkt)

def regex_tokenize(text):
    """Simple and robust tokenizer using regex; does not require NLTK punkt."""
    return token_re.findall(text)

def preprocess_text(text):
    """Clean, tokenize (regex), remove stopwords, and lemmatize."""
    if not isinstance(text, str):
        text = str(text)
    text = url_re.sub('', text)
    text = mention_re.sub('', text)
    text = nonalpha_re.sub('', text).lower()
    tokens = regex_tokenize(text)
    clean_tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(clean_tokens)

# --- Cache BERT Pipeline ---
@st.cache_resource(show_spinner=False)
def load_bert():
    try:
        return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    except Exception:
        # If model cannot be loaded (no internet or missing torch), return None and app will continue.
        return None

bert_pipeline = load_bert()

def get_bert_sentiment(text):
    if not bert_pipeline:
        return "Neutral"
    # limit input length to speed up inference
    res = bert_pipeline(text[:512])[0]
    if res["label"] == "POSITIVE" and res["score"] > 0.6:
        return "Positive"
    elif res["label"] == "NEGATIVE" and res["score"] > 0.6:
        return "Negative"
    else:
        return "Neutral"

# --- Visualization Helpers ---
def plot_sentiment_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    # ensure order exists
    order = ["Positive", "Negative", "Neutral"]
    counts = df['sentiment'].value_counts().reindex(order).fillna(0)
    ax.bar(counts.index, counts.values)
    ax.set_title("Sentiment Distribution", fontsize=14)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    st.pyplot(fig)

def plot_confusion_matrix_func(cm, labels, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)

# --- App Sidebar ---
st.sidebar.header("⚙️ Controls")
mode = st.sidebar.radio("Select Mode", ["Manual Tweet Input", "Upload CSV File"])
quick_mode = st.sidebar.checkbox("⚡ Enable Quick Mode (limit data size for speed)", value=True)

# --- Manual Input ---
if mode == "Manual Tweet Input":
    tweet = st.text_area("✍ Enter a political tweet below:", height=120)
    if st.button("Analyze Tweet"):
        if not tweet or not tweet.strip():
            st.warning("Please enter a tweet.")
        else:
            cleaned = preprocess_text(tweet)
            st.write(f"🧹 **Cleaned Tweet:** {cleaned}")

            # Show tokenization (regex-based) and lemmatized tokens
            tokens = regex_tokenize(re.sub(r'[^A-Za-z\s]', '', tweet).lower())
            tokens_no_stop = [t for t in tokens if t not in stop_words]
            lemmatized_tokens = [lemmatizer.lemmatize(t) for t in tokens_no_stop]

            with st.expander("Tokenization and preprocessing details", expanded=False):
                st.markdown(f"**Raw tokens:** {tokens}")
                st.markdown(f"**Tokens without stopwords:** {tokens_no_stop}")
                st.markdown(f"**Lemmatized tokens:** {lemmatized_tokens}")

            col1, col2, col3 = st.columns(3)
            with col1:
                if bert_pipeline:
                    bert_pred = get_bert_sentiment(tweet)
                    st.metric("BERT Prediction", bert_pred)
                else:
                    st.metric("BERT Prediction", "Unavailable")

            if "models_trained" not in st.session_state or not st.session_state.models_trained:
                st.info("Train models first by uploading a dataset.")
            else:
                vectorized = st.session_state.vectorizer.transform([cleaned])
                with col2:
                    lr_pred = st.session_state.models["Logistic Regression"].predict(vectorized)[0]
                    st.metric("Logistic Regression", lr_pred)
                with col3:
                    nb_pred = st.session_state.models["Multinomial Naive Bayes"].predict(vectorized)[0]
                    st.metric("Naive Bayes", nb_pred)

# --- CSV Upload ---
else:
    uploaded = st.file_uploader("📁 Upload CSV file (must contain text + sentiment columns)", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        # robust column detection
        text_col = next((c for c in df.columns if c.lower() in ["tweet", "text", "body", "tweet_text"]), None)
        sent_col = next((c for c in df.columns if c.lower() in ["sentiment", "label", "class", "category"]), None)

        if not text_col or not sent_col:
            st.error("CSV must contain a tweet/text column and a sentiment/label column (e.g., 'tweet' and 'sentiment').")
        else:
            df = df[[text_col, sent_col]].rename(columns={text_col: "tweet", sent_col: "sentiment"})
            df.dropna(subset=["tweet", "sentiment"], inplace=True)
            df["sentiment"] = df["sentiment"].astype(str).str.capitalize().str.strip()
            valid = ["Positive", "Negative", "Neutral"]
            df = df[df["sentiment"].isin(valid)].reset_index(drop=True)

            if df.empty:
                st.error("No valid sentiment rows found after filtering for Positive/Negative/Neutral.")
            else:
                if quick_mode and len(df) > 1000:
                    df = df.sample(1000, random_state=42).reset_index(drop=True)
                    st.info("⚡ Quick Mode: Using 1000 random rows for faster training.")

                st.write(f"✅ Loaded {len(df)} tweets.")
                st.dataframe(df.head())
                plot_sentiment_distribution(df)

                # Preprocess
                st.info("Preprocessing tweets... please wait ⏳")
                progress = st.progress(0)
                cleaned_list = []
                for i, t in enumerate(df["tweet"]):
                    cleaned_list.append(preprocess_text(t))
                    # update progress occasionally to keep UI responsive
                    if (i + 1) % max(1, len(df) // 20) == 0:
                        progress.progress(int((i + 1) / len(df) * 100))
                df["cleaned"] = cleaned_list
                progress.progress(100)

                # Train/test split (handle small/unbalanced datasets)
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        df["cleaned"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
                    )
                except ValueError:
                    X_train, X_test, y_train, y_test = train_test_split(
                        df["cleaned"], df["sentiment"], test_size=0.2, random_state=42
                    )

                # TF-IDF Vectorization
                vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
                X_train_tfidf = vectorizer.fit_transform(X_train)
                X_test_tfidf = vectorizer.transform(X_test)

                # Train Models
                st.info("Training models... 🔄")
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=1000, solver='liblinear'),
                    "Multinomial Naive Bayes": MultinomialNB(),
                }
                results = {}

                for name, model in models.items():
                    with st.spinner(f"Training {name}..."):
                        model.fit(X_train_tfidf, y_train)
                        y_pred = model.predict(X_test_tfidf)
                        results[name] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                        cm = confusion_matrix(y_test, y_pred, labels=valid)
                        plot_confusion_matrix_func(cm, valid, f"{name} Confusion Matrix")
                        st.success(f"{name} Accuracy: {accuracy_score(y_test, y_pred):.2%}")

                # Cache trained models
                st.session_state.vectorizer = vectorizer
                st.session_state.models = models
                st.session_state.models_trained = True

                # --- BERT Comparison (Optional, sample) ---
                if bert_pipeline:
                    st.info("Running BERT on a 100-sample subset for comparison...")
                    sample_size = min(100, len(X_test))
                    if sample_size > 0:
                        sample_X = X_test.sample(sample_size, random_state=1)
                        sample_y = y_test[sample_X.index]
                        bert_preds = [get_bert_sentiment(t) for t in sample_X]
                        results["BERT"] = classification_report(sample_y, bert_preds, output_dict=True, zero_division=0)
                        st.success(f"BERT Accuracy (sample): {accuracy_score(sample_y, bert_preds):.2%}")
                    else:
                        st.warning("Test set too small for BERT sample.")

                # --- Compare Models (F1 scores) ---
                st.subheader("📊 Model F1-Score Comparison")
                f1_scores = {m: r["macro avg"]["f1-score"] for m, r in results.items()}
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.bar(list(f1_scores.keys()), list(f1_scores.values()))
                ax.set_ylim(0, 1)
                ax.set_title("Model F1-Score Comparison")
                st.pyplot(fig)

                st.success("✅ All models trained and compared successfully!")
