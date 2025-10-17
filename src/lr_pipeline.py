import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import joblib
import os

# ------------------------------
# 1️⃣ Load dataset
# ------------------------------
raw_path = '../data/raw/kickstarter_with_target.csv'
df = pd.read_csv(raw_path)

# Keep only relevant columns
columns_to_keep = [
    'goal_usd', 'usd_pledged', 'name', 'name_length', 'duration',
    'start_month', 'end_month', 'main_category', 'country', 'Success_Status'
]
df = df[columns_to_keep]

# ------------------------------
# 2️⃣ Balance and sample 40k rows
# ------------------------------
success = df[df['Success_Status'] == 1]
failure = df[df['Success_Status'] == 0]
min_len = min(len(success), len(failure), 20000)
success_sample = success.sample(n=min_len, random_state=42)
failure_sample = failure.sample(n=min_len, random_state=42)
df_balanced = pd.concat([success_sample, failure_sample]).sample(frac=1, random_state=42)

# ------------------------------
# 3️⃣ Feature engineering
# ------------------------------
# Numeric features
df_balanced['goal_usd'] = np.log1p(df_balanced['goal_usd'])
df_balanced['usd_pledged'] = np.log1p(df_balanced['usd_pledged'])
df_balanced['pledge_ratio'] = df_balanced['usd_pledged'] / (df_balanced['goal_usd'] + 1)

numeric_features = ['goal_usd', 'usd_pledged', 'pledge_ratio', 'name_length', 'duration', 'start_month', 'end_month']
X_numeric = df_balanced[numeric_features]
scaler = StandardScaler()
X_numeric_scaled = scaler.fit_transform(X_numeric)

# Text features (SVD 100 components)
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
X_text = tfidf.fit_transform(df_balanced['name'])
svd = TruncatedSVD(n_components=100, random_state=42)
X_text_reduced = svd.fit_transform(X_text)

# Categorical features (LabelEncode)
categorical_features = ['main_category', 'country']
for col in categorical_features:
    le = LabelEncoder()
    df_balanced[col] = le.fit_transform(df_balanced[col])
X_categorical = df_balanced[categorical_features].values

# Combine all features
X = np.hstack([X_numeric_scaled, X_categorical, X_text_reduced])
y = df_balanced['Success_Status'].values

# ------------------------------
# 4️⃣ Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 5️⃣ Logistic Regression (ultra-fast)
# ------------------------------
logreg = LogisticRegression(class_weight='balanced', max_iter=500, random_state=42, n_jobs=-1)
print("Training Logistic Regression...")
logreg.fit(X_train, y_train)

# ------------------------------
# 6️⃣ Evaluation
# ------------------------------
y_pred = logreg.predict(X_test)
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n🧮 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ------------------------------
# 7️⃣ Save model and preprocessing objects
# ------------------------------
os.makedirs('../models', exist_ok=True)
joblib.dump(logreg, '../models/logreg_model_40k_fast.pkl')
joblib.dump(scaler, '../models/scaler_40k_fast.pkl')
joblib.dump(tfidf, '../models/tfidf_vectorizer_40k.pkl')
joblib.dump(svd, '../models/svd_40k.pkl')

print("\n✅ Model, scaler, TF-IDF, and SVD saved in '../models/'")
