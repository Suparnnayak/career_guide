import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib

# Step 1: Data Preprocessing
# Load the synthetic dataset from the CSV file.
# Note: This code assumes the CSV file is named 'unemployment_data.csv' and is in the same directory.
# You can replace this with your actual file path if needed.
try:
    df = pd.read_csv('unemployment_data.csv')
except FileNotFoundError:
    print("Error: 'unemployment_data.csv' not found. Creating a small sample dataframe for demonstration.")
    # Create a small, simplified DataFrame for demonstration if the file doesn't exist
    data = {
        'ID': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'Age_Group': ['45–54', '55–64', '15–24', '35–44', '25–34', '15–24', '55–64', '45–54', '25–34', '35–44'],
        'Gender': ['M', 'M', 'F', 'F', 'M', 'F', 'M', 'M', 'F', 'F'],
        'Education': ['Graduate', 'Graduate', 'Secondary', 'Postgraduate', 'Graduate', 'Secondary', 'Primary', 'Graduate', 'Some College', 'Postgraduate'],
        'Skillset': ['Python', 'Crop Management', 'Sales', 'Welding', 'Nursing', 'Customer Service', 'Welding', 'Cloud Computing', 'Carpentry', 'Teaching'],
        'Sector': ['IT Services', 'Agriculture', 'Retail', 'Construction Industry', 'Healthcare', 'Retail', 'Construction Industry', 'IT Services', 'Construction Industry', 'Education'],
        'Location': ['Urban', 'Rural', 'Rural', 'Urban', 'Urban', 'Urban', 'Rural', 'Urban', 'Rural', 'Urban'],
        'Employment_History': ['Employed', 'Employed', 'Employed', 'Unemployed', 'Employed', 'Employed', 'Employed', 'Employed', 'Unemployed', 'Employed'],
        'Unemployed_Next (Target)': [0, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    }
    df = pd.DataFrame(data)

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

# Step 2: Splitting the Data
# Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Training the Model
# Create a pipeline that first preprocesses the data and then trains the model
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, solver='liblinear')) # 'liblinear' is a good solver for small datasets
])

# Train the model
print("Training the Logistic Regression model...")
model_pipeline.fit(X_train, y_train)
print("Training complete!")

# Step 4: Prediction and Probability Output
# Predict the class (0 or 1) for the test set
y_pred = model_pipeline.predict(X_test)

# Predict the probability of being unemployed (class 1)
# The output is an array where the first column is the probability of class 0 (employed)
# and the second column is the probability of class 1 (unemployed).
y_pred_proba = model_pipeline.predict_proba(X_test)
unemployed_probabilities = y_pred_proba[:, 1]

# Step 5: Evaluation and Results
print("\n--- Model Evaluation ---")
# Print overall accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Print a detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Print the ROC AUC score, which is a good metric for probability-based models
roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
print(f"ROC AUC Score: {roc_auc:.2f}")

print("\n--- Sample of Predicted Probabilities ---")
# Create a small DataFrame to show the raw data, actual status, and predicted probability
results_df = X_test.copy()
results_df['Actual_Status'] = y_test
results_df['Predicted_Probability_Unemployed'] = unemployed_probabilities
results_df['Predicted_Class'] = y_pred
results_df = results_df.reset_index(drop=True)

print(results_df.head(10))

# Step 6: Saving the Model
# Use joblib to save the entire pipeline to a file
model_filename = 'unemployment_model.joblib'
joblib.dump(model_pipeline, model_filename)

print(f"\nModel successfully saved to '{model_filename}'")
