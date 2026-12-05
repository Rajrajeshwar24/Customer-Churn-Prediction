
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df):

    os.makedirs("Outputs", exist_ok=True)

    
    plt.figure(figsize=(7, 5))

    sns.countplot(data=df, x='Churn')

    plt.title("Customer Churn Distribution")
    plt.savefig("outputs/churn_distribution.png")
    plt.show()

    
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x='Contract',
        hue='Churn'
    )

    plt.title("Contract Type vs Churn")
    plt.xticks(rotation=20)

    plt.savefig("outputs/contract_churn.png")
    plt.show()

    
    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x='Churn',
        y='MonthlyCharges'
    )

    plt.title("Monthly Charges vs Churn")

    plt.savefig("outputs/monthly_charges.png")
    plt.show()

    
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x='tenure',
        hue='Churn',
        multiple='stack'
    )

    plt.title("Customer Tenure vs Churn")

    plt.savefig("outputs/tenure_churn.png")
    plt.show()

    
    print("\nChurn Percentage:")
    print(df['Churn'].value_counts(normalize=True) * 100)


if __name__ == "__main__":

    print("Starting EDA...")

    # Load cleaned dataset
    df = pd.read_csv("data/cleaned_churn.csv")

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)

    # Perform EDA
    perform_eda(df)

    print("EDA completed successfully!")
