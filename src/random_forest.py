# random_forest_fast_test_updated.py
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# ------------------------------
# 1️⃣ Load preprocessed dataset
# ------------------------------
processed_path = '../data/processed/processed_data_40k_final.csv'
df = pd.read_csv(processed_path)

# ------------------------------
# 2️⃣ Features and target
# ------------------------------
X = df.drop(columns=['Success_Status'])
y = df['Success_Status']

# ------------------------------
# 3️⃣ Use a moderate subset for faster training
# ------------------------------
X, _, y, _ = train_test_split(X, y, train_size=0.7, random_state=42, stratify=y)

# ------------------------------
# 4️⃣ Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 5️⃣ Random Forest with RandomizedSearchCV
# ------------------------------
param_dist = {
    'n_estimators': [150, 200],        # moderate number of trees
    'max_depth': [20, None],           # allow deeper trees
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2'],  # slightly more variety
    'bootstrap': [True]
}

rf = RandomForestClassifier(class_weight='balanced', random_state=42)

random_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=15,       # 15 random combinations
    cv=3,            # 3-fold CV
    scoring='f1',
    n_jobs=-1,
    verbose=2,
    random_state=42
)

print("Training Random Forest (optimized for ~15 min)...")
random_search.fit(X_train, y_train)

print("\n✅ Best hyperparameters:", random_search.best_params_)

# ------------------------------
# 6️⃣ Evaluate on test set
# ------------------------------
best_rf = random_search.best_estimator_
y_pred = best_rf.predict(X_test)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n🧮 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ------------------------------
# 7️⃣ Save trained model
# ------------------------------
os.makedirs('../models', exist_ok=True)
joblib.dump(best_rf, '../models/random_forest_fast_test_optimized.pkl')
print("✅ Trained Random Forest model saved to '../models/'")
