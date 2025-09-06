import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Step 1: Data Preprocessing (Replicated from previous script)
# Load the dataset from the CSV file.
try:
    df = pd.read_csv('unemployment_data.csv')
except FileNotFoundError:
    print("Error: 'unemployment_data.csv' not found. Cannot train or save the model.")
    exit()

# Define the features (X) and the target variable (y)
X = df.drop(columns=['ID', 'Unemployed_Next (Target)'])
y = df['Unemployed_Next (Target)']

# Identify categorical and numerical columns for preprocessing
categorical_features = X.select_dtypes(include=['object']).columns

# Create a preprocessing pipeline for one-hot encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# Create the full pipeline with the preprocessor and classifier
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, solver='liblinear'))
])

# Step 2: Training the Model
print("Training the model...")
model_pipeline.fit(X, y) # Training on the entire dataset for deployment
print("Training complete!")

# Step 3: Saving the Model
# Use joblib to save the entire pipeline to a file
model_filename = 'unemployment_model.joblib'
joblib.dump(model_pipeline, model_filename)

print(f"Model successfully saved to '{model_filename}'")
