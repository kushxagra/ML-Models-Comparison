# =====================================
# Comparison of Machine Learning Algorithms
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)

# ML Algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# -------------------------------
# 1. Load & preprocess dataset
# -------------------------------
df = pd.read_csv("vehicles.csv", nrows=1000)

# Keep useful columns
cols = ['price', 'year', 'manufacturer', 'model', 'condition',
        'cylinders', 'fuel', 'odometer', 'title_status',
        'transmission', 'drive', 'type']
df = df[cols]

# Clean cylinders column
df['cylinders'] = df['cylinders'].str.extract(r'(\d+)')
df['cylinders'] = pd.to_numeric(df['cylinders'], errors='coerce')

# Drop NA
df.dropna(subset=cols, inplace=True)

# Encode categoricals
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))

# Target: expensive if price > median
df['is_expensive'] = (df['price'] > df['price'].median()).astype(int)

X = df.drop(['price', 'is_expensive'], axis=1)
y = df['is_expensive']

# -------------------------------
# 2. Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 3. Define ML models
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = []

# -------------------------------
# 4. Train & Evaluate
# -------------------------------
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan

    results.append([name, acc, bal_acc, f1, roc])

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

    # ROC Curve (if probability available)
    if y_proba is not None:
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title(f"ROC Curve - {name}")
        plt.show()

# -------------------------------
# 5. Summary Comparison
# -------------------------------
results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Balanced Accuracy", "F1 Score", "ROC AUC"])
print(results_df)

# Barplot comparison
results_df_melt = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
plt.figure(figsize=(12,6))
sns.barplot(x="Model", y="Score", hue="Metric", data=results_df_melt)
plt.title("Model Comparison on Used Cars Dataset")
plt.xticks(rotation=45)
plt.ylim(0, 1.05)
plt.show()
