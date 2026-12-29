"""Naive Bayes sentiment analysis of market-related text."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def run_sentiment(csv, out):
    df = pd.read_csv(csv).dropna()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), MultinomialNB())
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pred = cross_val_predict(model, df["headline"], df["sentiment"], cv=cv)
    report = (f"5-fold accuracy: {accuracy_score(df['sentiment'], pred):.2f} "
              f"on {len(df)} headlines\n\n"
              + classification_report(df["sentiment"], pred, zero_division=0))
    (out / "sentiment_report.txt").write_text(report)
    return model.fit(df["headline"], df["sentiment"]), report
