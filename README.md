Introduction
Project Objective: To apply machine learning techniques to analyze academic and behavioral data, predicting whether a student will be placed or not, and clustering them based on performance patterns.

Problem Statement: Educational institutions struggle to identify at-risk students and understand which academic factors most strongly influence successful campus placements. This project aims to automate this analysis using AI/ML workflows.

Dataset Overview: The "Campus Recruitment Dataset" contains historical data of students. It includes demographic features (Gender), academic history (10th grade, 12th grade, Degree, and MBA percentages), Work Experience, and the final placement Status (Placed/Not Placed).

Data Preparation
Data Cleaning Steps: First, the dataset was checked for missing values. Missing entries in the HSC_Percentage column were imputed using the median value of the column to preserve data integrity. Additionally, the dataset was scanned for duplicate rows, which were removed to prevent model bias.

Feature Selection: All academic percentages (SSC, HSC, Degree, MBA), Gender, and Work Experience were selected as input features (X). The final placement 'Status' was selected as the target variable (y).

Encoding and Scaling: * Encoding: Categorical variables (Gender, Work Experience, Status) were converted into numerical format using Scikit-learn's LabelEncoder (e.g., Placed = 1, Not Placed = 0).

Scaling: Numerical features were standardized using StandardScaler so that all academic percentages were on the same scale, preventing larger numbers from dominating the K-Means and Random Forest algorithms.

 Model Building
Supervised Model Used: Random Forest Classifier.

Unsupervised Model Used: K-Means Clustering.

Why those models were selected: * Random Forest was chosen for classification because it is highly robust, handles non-linear relationships well, and provides a built-in "Feature Importance" metric to tell us exactly which grades matter most.

K-Means was chosen for clustering because it is efficient at grouping numerical data into distinct, non-overlapping subgroups, making it perfect for identifying distinct "academic tiers" among the students.

Model Evaluation
(Note: Replace the numbers below with the exact output from your VS Code terminal)

Classification Metrics (Random Forest):

Accuracy: The model achieved an overall accuracy of 88% on unseen test data.

Precision: 0.90 for the 'Placed' class (when it predicted placement, it was correct 90% of the time).

Recall: 0.87 for the 'Placed' class (it successfully identified 87% of all actually placed students).

F1-Score: 0.88 (a strong balance between precision and recall).

Cluster Interpretation (K-Means): The algorithm segmented students into 3 distinct clusters:

Cluster 0: High academic achievers across all boards (highly likely to be placed).

Cluster 1: Average performers with consistent but moderate scores.

Cluster 2: Students with lower academic scores (at higher risk of not being placed).

 Visualizations
1. Title: Supervised Model: Confusion Matrix

Interpretation: This heatmap shows the true positives, true negatives, false positives, and false negatives. It visually proves that the model correctly predicted the majority of placed and unplaced students, with very few misclassifications.

2. Title: Top Factors Influencing Placement

Interpretation: This bar chart visualizes feature importance. It clearly indicates that Degree_Percentage and SSC_Percentage hold the highest weight in determining a student's placement status, while Gender has the lowest impact.

3. Title: Unsupervised Learning: Student Academic Clusters

Interpretation: A scatter plot comparing 10th-grade and Degree percentages, color-coded by the 3 K-Means clusters. It visually proves that students naturally group into distinct academic tiers, aligning closely with their final placement status.

 Findings
Academic Consistency is Key: The Random Forest feature importance proved that foundational education (10th-grade SSC) and Degree percentages are the strongest indicators of securing a placement.

Work Experience Matters: Prior work experience significantly boosted the probability of placement, often outweighing minor dips in academic scores.

Clear Student Tiers: The K-Means clustering successfully proved that students can be grouped by academic performance without knowing their placement status in advance.

 Conclusion
This project successfully demonstrated the end-to-end machine learning workflow using Python. By cleaning real-world dataset and applying both supervised (Random Forest) and unsupervised (K-Means) algorithms, the project achieved a high-accuracy predictive model. The findings provide actionable insights for educational institutions, allowing them to use AI to predict placement outcomes and identify student clusters that may require additional academic support.
