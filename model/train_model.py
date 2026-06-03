import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# load synthetic data
df = pd.read_csv('data/synthetic_data.csv')

# features — must match exactly what app.py sends to the model
features = ['Age', 'Tumor size mm', 'Tumor budding encoded', 'Histological grade encoded']
target = 'Met status'

X = df[features]
y = df[target]

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# train
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

# evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print("Classification Report:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")

# save model and feature list
joblib.dump(model, 'model/risk_model.pkl')
joblib.dump(features, 'model/feature_names.pkl')
print("\nModel saved to model/risk_model.pkl")
print("Features saved to model/feature_names.pkl")