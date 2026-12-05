
import pandas as pd
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, roc_auc_score

from preprocessing import prepare_data


# Load cleaned dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Prepare data
X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)


# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

results = []
trained_models = {}

# Train models
for name, model in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
        
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    auc = roc_auc_score(y_test, probabilities)

    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'ROC_AUC': auc
    })

    trained_models[name] = pipeline

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("ROC-AUC:", auc)


# Compare results
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.sort_values(
    by='ROC_AUC',
    ascending=False
))

# Select best model based on ROC-AUC
best_name = results_df.sort_values(
    by='ROC_AUC',
    ascending=False
).iloc[0]['Model']

best_model = trained_models[best_name]

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/churn_model.pkl"
)

print("\nBest Model:", best_name)
print("Model saved successfully!")
