import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import CalibratedClassifierCV

df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

print("\nTarget Distribution:")
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))

print("\nClass Weights:", class_weights)

rf_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight=class_weights,
    random_state=42
)

model = CalibratedClassifierCV(
    estimator=rf_model,
    method='sigmoid',
    cv=5
)


model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

importances = []

for clf in model.calibrated_classifiers_:
    importances.append(clf.estimator.feature_importances_)

avg_importance = np.mean(importances, axis=0)

print("\nFeature Importance (Averaged):")
for i, col in enumerate(X.columns):
    print(f"{col}: {avg_importance[i]:.4f}")

joblib.dump(model, "risk_model.pkl")

print("\n Model saved successfully")