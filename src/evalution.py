
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

from preprocessing import prepare_data


# Load data
df = pd.read_csv("data/cleaned_churn.csv")

X_train, X_test, y_train, y_test, _ = prepare_data(df)

# Load model
model = joblib.load("models/churn_model.pkl")

# Predictions
y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# Classification report
print("Classification Report:")

print(classification_report(
    y_test,
    y_pred
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['No Churn', 'Churn']
).plot()

plt.title("Customer Churn Confusion Matrix")
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {auc:.2f}"
)

plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.show()
