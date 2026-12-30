# Expense Category Classifier

Predicts a category (Food, Groceries, Transport, Bills, Health, Shopping) from a short expense description.
Uses TF-IDF and logistic regression from Scikit-learn.

## Run
    pip install -r requirements.txt
    python train.py
    python predict.py "electricity bill"

## Limits
The data is a small, made-up sample (72 rows), so the test scores only show that the code works.
Add more real examples (with personal details removed) to improve it.
