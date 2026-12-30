"""Train a model that predicts an expense category from its description."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

data = pd.read_csv("expenses.csv")
x_train, x_test, y_train, y_test = train_test_split(
    data.description, data.category, test_size=0.25,
    stratify=data.category, random_state=42)

# TF-IDF turns text into numbers; logistic regression picks the category.
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                      LogisticRegression(max_iter=1000, C=10))
model.fit(x_train, y_train)
print(classification_report(y_test, model.predict(x_test), zero_division=0))

# Retrain on all rows before saving.
model.fit(data.description, data.category)
joblib.dump(model, "model.joblib")
