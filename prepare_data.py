# Import required libraries
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# Step 1: Load dataset from GitHub repository
data_path = "data/tourism.csv"

df = pd.read_csv(data_path)

print("Original Dataset Shape:", df.shape)

# Step 2: Create a copy of the dataset
df_clean = df.copy()

# Step 3: Remove duplicate records
df_clean = df_clean.drop_duplicates()

# Step 4: Remove unnecessary columns
columns_to_drop = [
    'CustomerID',
    'Unnamed: 0',
    'DurationOfPitch',
    'PitchSatisfactionScore',
    'NumberOfFollowups',
    'TypeofContact',
    'ProductPitched'
]

df_clean = df_clean.drop(
    columns=columns_to_drop,
    errors='ignore'
)

# Step 5: Standardize categorical values
df_clean['Gender'] = df_clean['Gender'].replace({
    'Fe Male': 'Female'
})

df_clean['MaritalStatus'] = df_clean['MaritalStatus'].replace({
    'Unmarried': 'Single'
})

print("Cleaned Dataset Shape:", df_clean.shape)

# Step 6: Separate features and target
X = df_clean.drop('ProdTaken', axis=1)

y = df_clean['ProdTaken']

# Step 7: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 8: Combine features and target
train_data = X_train.copy()
train_data['ProdTaken'] = y_train

test_data = X_test.copy()
test_data['ProdTaken'] = y_test

# Step 9: Create output folder
os.makedirs("processed_data", exist_ok=True)

# Step 10: Save datasets
train_data.to_csv(
    "processed_data/train.csv",
    index=False
)

test_data.to_csv(
    "processed_data/test.csv",
    index=False
)

print("Data preparation completed successfully!")

print("Training Dataset:", train_data.shape)
print("Testing Dataset:", test_data.shape)

print("Training and testing files saved.")
