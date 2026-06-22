# ==========================================
# MINI PROJECT: STUDENT PLACEMENT PREDICTION
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set style for high-quality visualizations
sns.set_theme(style="whitegrid")

# ------------------------------------------
# BONUS: CREATE SYNTHETIC DATASET FOR RUNNING IMMEDIATELY
# ------------------------------------------
# (This simulates a real Kaggle recruitment dataset)
np.random.seed(42)
n_students = 250

data = {
    'Gender': np.random.choice(['M', 'F'], size=n_students, p=[0.6, 0.4]),
    'SSC_Percentage': np.random.normal(loc=67, scale=10, size=n_students).clip(40, 95),
    'HSC_Percentage': np.random.normal(loc=66, scale=11, size=n_students).clip(40, 95),
    'Degree_Percentage': np.random.normal(loc=65, scale=8, size=n_students).clip(50, 90),
    'Work_Experience': np.random.choice(['Yes', 'No'], size=n_students, p=[0.3, 0.7]),
    'MBA_Percentage': np.random.normal(loc=62, scale=5, size=n_students).clip(50, 80),
    'Status': np.random.choice(['Placed', 'Not Placed'], size=n_students, p=[0.7, 0.3])
}

# Inject a few missing values on purpose to demonstrate cleaning
df_raw = pd.DataFrame(data)
df_raw.loc[np.random.choice(df_raw.index, 5), 'HSC_Percentage'] = np.nan

# Save to CSV so you have a local copy in your VS Code workspace
df_raw.to_csv('student_placement_data.csv', index=False)


# ==========================================
# METHODOLOGY IN EXECUTION
# ==========================================

print("--- METHODOLOGY 7.1: DATASET UNDERSTANDING ---")
# Load the dataset
df = pd.read_csv('student_placement_data.csv')

# Display rows, columns, and data types
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
print("Dataset Features & Info:")
print(df.info())
print("\nFirst 5 Rows of Data:")
print(df.head())
print("-" * 50)


print("\n--- METHODOLOGY 7.2: DATA PREPROCESSING ---")
# 1. Handle missing values (Fill numerical missing entries with the column median)
print(f"Missing values before cleaning:\n{df.isnull().sum()}")
df['HSC_Percentage'] = df['HSC_Percentage'].fillna(df['HSC_Percentage'].median())

# 2. Remove duplicates
duplicate_count = df.duplicated().sum()
print(f"\nFound and removed {duplicate_count} duplicate rows.")
df.drop_duplicates(inplace=True)

# 3. Encode categorical variables (Convert strings to numbers)
label_encoders = {}
categorical_cols = ['Gender', 'Work_Experience', 'Status']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Saved for tracking (e.g., Placed = 1, Not Placed = 0)

# 4. Split data into features (X) and target variable (y)
X = df.drop('Status', axis=1)
y = df['Status']

# 5. Split data into training (80%) and testing sets (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Scale numerical features (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Preprocessing complete: Data cleaned, encoded, and scaled.")
print("-" * 50)


print("\n--- METHODOLOGY 7.3: MACHINE LEARNING MODEL DEVELOPMENT ---")
# --- Supervised Learning: Random Forest Classifier ---
supervised_model = RandomForestClassifier(n_estimators=100, random_state=42)
supervised_model.fit(X_train_scaled, y_train)  # Training
y_pred = supervised_model.predict(X_test_scaled)  # Testing

# --- Unsupervised Learning: K-Means Clustering ---
# Cluster features across the entire scaled dataset to find hidden academic patterns
all_features_scaled = scaler.fit_transform(X)
kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Student_Cluster'] = kmeans_model.fit_predict(all_features_scaled)
print("Supervised (Random Forest) and Unsupervised (K-Means) models built successfully.")
print("-" * 50)


print("\n--- METHODOLOGY 7.4: MODEL EVALUATION & VISUALIZATION ---")
# 1. Evaluate Supervised Model Performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Supervised Model Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Placed', 'Placed']))

# Generate Confusion Matrix data
cm = confusion_matrix(y_test, y_pred)

# 2. Plotting Visualizations (Matplotlib & Seaborn)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot A: Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Not Placed', 'Placed'], 
            yticklabels=['Not Placed', 'Placed'], ax=axes[0])
axes[0].set_title('Supervised Model: Confusion Matrix')
axes[0].set_xlabel('Predicted Status')
axes[0].set_ylabel('Actual Status')

# Plot B: Feature Importance
importances = supervised_model.feature_importances_
indices = np.argsort(importances)[::-1]
sns.barplot(x=importances[indices], y=X.columns[indices], ax=axes[1], palette='viridis')
axes[1].set_title('Top Factors Influencing Placement')
axes[1].set_xlabel('Importance Score')

# Plot C: Unsupervised Clusters
sns.scatterplot(x=df['Degree_Percentage'], y=df['SSC_Percentage'], 
                hue=df['Student_Cluster'], palette='Set1', style=df['Status'], ax=axes[2], s=80)
axes[2].set_title('Unsupervised Learning: Student Academic Clusters')
axes[2].set_xlabel('Degree Percentage')
axes[2].set_ylabel('10th (SSC) Percentage')

# Show and save the plots for your report/PPT
plt.tight_layout()
plt.savefig('project_results_dashboard.png', dpi=300)
print("\nDashboard saved as 'project_results_dashboard.png'. Inspect the plot window to see your trends!")
plt.show()
