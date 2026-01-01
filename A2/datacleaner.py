import pandas as pd

# Load your original file
df = pd.read_csv('AI_A2 - Breast Cancer Wisconsin (Diagnostic) Data Set.csv')

# 1. Drop the empty column and the ID column
df_cleaned = df.drop(columns=['Unnamed: 32'])

# 2. Clean up column names
df_cleaned.columns = df_cleaned.columns.str.strip()

# 3. Save it locally
df_cleaned.to_csv('Cleaned_Breast_Cancer_Data.csv', index=False)

print("File 'Cleaned_Breast_Cancer_Data.csv' has been created!")