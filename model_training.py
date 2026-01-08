import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load Data
data_path = os.path.join(BASE_DIR, 'data', 'customer_support_tickets.csv')
print(f"Loading data from: {data_path}")
df = pd.read_csv(data_path)

print(f"Dataset shape: {df.shape}")
print(df.head())

# 2. Preprocessing
# Combine relevant text if needed, here we just use 'text'
X = df['text']
y_category = df['category']
y_priority = df['priority']

# TF-IDF Vectorization
print("Vectorizing text...")
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf.fit_transform(X)

# 3. Model Training - Category
print("\n--- Training Category Classifier ---")
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y_category, test_size=0.2, random_state=42)

clf_category = LogisticRegression(random_state=42, max_iter=1000)
clf_category.fit(X_train, y_train)

y_pred_cat = clf_category.predict(X_test)
print("Category Accuracy:", accuracy_score(y_test, y_pred_cat))
print(classification_report(y_test, y_pred_cat))

# 4. Model Training - Priority
print("\n--- Training Priority Classifier ---")
clf_priority = RandomForestClassifier(random_state=42)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_tfidf, y_priority, test_size=0.2, random_state=42)

clf_priority.fit(X_train_p, y_train_p)

y_pred_p = clf_priority.predict(X_test_p)
print("Priority Accuracy:", accuracy_score(y_test_p, y_pred_p))
print(classification_report(y_test_p, y_pred_p))

# 5. Save Models and Vectorizer
print("\nSaving models...")
models_dir = os.path.join(BASE_DIR, 'models')
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

joblib.dump(clf_category, os.path.join(models_dir, 'category_model.pkl'))
joblib.dump(clf_priority, os.path.join(models_dir, 'priority_model.pkl'))
joblib.dump(tfidf, os.path.join(models_dir, 'tfidf_vectorizer.pkl'))

print(f"Done! Models saved to '{models_dir}' directory.")
