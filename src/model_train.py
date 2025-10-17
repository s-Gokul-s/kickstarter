import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import joblib


# ------------------------------
# Load preprocessed dataset
# ------------------------------
processed_path = '../data/processed/processed_data_40k.csv'
df = pd.read_csv(processed_path)

# ------------------------------
# Numeric features
# ------------------------------
numeric_features = ['goal_usd', 'name_length', 'duration', 'start_month', 'end_month']

# Log-transform goal_usd
df['goal_usd'] = np.log1p(df['goal_usd'])

X_numeric = df[numeric_features]

# ------------------------------
# TF-IDF features from 'name'
# ------------------------------
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
X_text = tfidf.fit_transform(df['name'])

# ------------------------------
# Categorical features
# ------------------------------
categorical_features = [col for col in df.columns if col.startswith('main_category_') or col.startswith('country_')]
X_categorical = df[categorical_features]

# ------------------------------
# Combine all features
# ------------------------------
# Scale numeric features
scaler = StandardScaler()
X_numeric_scaled = scaler.fit_transform(X_numeric)

# Combine numeric + categorical + text features
X = hstack([X_numeric_scaled, X_categorical.values, X_text])
y = df['Success_Status']

# ------------------------------
# Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# Hyperparameter tuning
# ------------------------------
param_grid = {
    'C': [1, 10, 50],
    'gamma': ['scale', 'auto'],
    'kernel': ['rbf']
}

grid = GridSearchCV(
    SVC(class_weight='balanced', random_state=42),
    param_grid,
    cv=3,
    scoring='f1',
    n_jobs=-1,
    verbose=2
)

print("Training SVM with GridSearchCV...")
grid.fit(X_train, y_train)

print("\nBest hyperparameters:", grid.best_params_)

# ------------------------------
# Evaluate
# ------------------------------
best_svm = grid.best_estimator_
y_pred = best_svm.predict(X_test)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n🧮 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ------------------------------
# Save model, scaler, and TF-IDF vectorizer
# ------------------------------
joblib.dump(best_svm, '../models/svm_model_40k_final.pkl')
joblib.dump(scaler, '../models/scaler_40k_final.pkl')
joblib.dump(tfidf, '../models/tfidf_vectorizer_40k.pkl')

print("\nTrained SVM model, scaler, and TF-IDF vectorizer saved in '../models/'")
