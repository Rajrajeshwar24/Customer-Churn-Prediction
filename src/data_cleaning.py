import numpy as np 
import pandas as pd 
import os 
def load_data(path):
    if not os.path.exists(path):
         raise FileNotFoundError(f"Dataset not found: {path}")

    df=pd.read_csv(path)
    print("DataSet loaded Success")
    print("shape",df.shape )
    print("Data type",df.dtypes)

    return df

def cleaning(df):
     df=df.drop_duplicates().copy()
     df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
     df['TotalCharges']=df['TotalCharges'].fillna(df['TotalCharges'].median())
     df=df.drop(columns=['customerID'],errors='ignore')
     print("Data cleaning Successfully")
     print("Missing Values",df.isnull().sum())
     return df
if __name__=="__main__":
     df=load_data("C:/Users/Hp/OneDrive/Documents/Custom Office Templates/OneDrive/Desktop/Customer_Churn_Predication"
     "/Data/Raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
     cleaned_df =cleaning(df)
     os.makedirs("data",exist_ok=True)
     cleaned_df.to_csv("data/cleaned_churn.csv",
        index=False)
     print("Cleanned Dataset Sucessfully")