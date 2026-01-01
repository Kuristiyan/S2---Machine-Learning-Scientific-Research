import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
df = pd.read_csv('Cleaned_Breast Cancer Wisconsin (Diagnostic) Data Set.csv')

# Separate features and target
X = df.drop(columns=['id', 'diagnosis'])
y = df['diagnosis'].map({'M': 1, 'B': 0})

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=69, stratify=y
)

# Range of k values to test
k_range = range(1, 11)
cv_scores = []

# Evaluate each k using 5-fold cross-validation
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

# Calculate misclassification error
mse = [1 - x for x in cv_scores]

# Plot the elbow curve
plt.figure(figsize=(8,5))
plt.plot(k_range, mse, marker='o')
plt.title('Elbow Method: Optimal k for KNN')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Misclassification Error')
plt.xticks(k_range)
plt.grid(True)
plt.show()

# Find the k with minimum error
optimal_k = k_range[np.argmin(mse)]
print(f'Optimal number of neighbors: {optimal_k}')
