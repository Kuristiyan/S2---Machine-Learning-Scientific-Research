import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix

# Loads Dataset
df = pd.read_csv('Cleaned_Breast Cancer Wisconsin (Diagnostic) Data Set.csv')

# Selects Features and Label
X = df.drop(columns = ['id', 'diagnosis'])
y = df['diagnosis'].map({'M': 1, 'B': 0}) # Transforms Labels to Binary

# Standardizes Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splits Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size = 0.2, random_state = 69, stratify = y
)

# Trains Logistic Regression Model
log_reg = LogisticRegression(solver = 'lbfgs', max_iter = 1000, random_state = 69)
log_reg.fit(X_train, y_train)

lr_pred = log_reg.predict(X_test)
lr_prob = log_reg.predict_proba(X_test)[:, 1]

# Evaluates Logistic Regression Model
lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

# Displays Logistic Regression Results in 4 Decimal Places
print(" Logistic Regression Results")
print(f"Accuracy: {lr_accuracy:.4f}")
print(f"Precision: {lr_precision:.4f}")
print(f"Recall: {lr_recall:.4f}")
print(f"F1 Score: {lr_f1:.4f}")

# Displays LR Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

# Trains K-Nearest Neighbors Model
knn = KNeighborsClassifier(n_neighbors = 3) 
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)
knn_prob = knn.predict_proba(X_test)[:, 1]

# Evaluates K-Nearest Neighbors Model
knn_accuracy = accuracy_score(y_test, knn_pred)
knn_precision = precision_score(y_test, knn_pred)
knn_recall = recall_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred)

# Displays KNN Results in 4 Decimal Places
print("KNN Results (k = 3)")
print(f"Accuracy: {knn_accuracy:.4f}")
print(f"Precision: {knn_precision:.4f}")
print(f"Recall: {knn_recall:.4f}")
print(f"F1 Score: {knn_f1:.4f}")

# Displays KNN Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, knn_pred))

# Plots ROC Curves 
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
roc_auc_lr = auc(fpr_lr, tpr_lr)

fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_prob)
roc_auc_knn = auc(fpr_knn, tpr_knn)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {roc_auc_lr:.4f})")
plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {roc_auc_knn:.4f})")
plt.plot([0, 1], [0, 1], 'k--', label="Random Classifier")

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

# Plots Confusion Matrices
cm_lr = confusion_matrix(y_test, lr_pred)
cm_knn = confusion_matrix(y_test, knn_pred)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.subplot(1, 2, 2)
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens')
plt.title("KNN Confusion Matrix (k = 3)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

# Plots Combined Performance Metrics Comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
lr_scores = [lr_accuracy, lr_precision, lr_recall, lr_f1]
knn_scores = [knn_accuracy, knn_precision, knn_recall, knn_f1]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))
bars1 = plt.bar(x - width/2, lr_scores, width, label='Logistic Regression')
bars2 = plt.bar(x + width/2, knn_scores, width, label='KNN (k=3)')

for bar in bars1:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height/2,
             f"{height:.4f}", ha='center', va='center', color='white', fontsize=10, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height/2,
             f"{height:.4f}", ha='center', va='center', color='white', fontsize=10, fontweight='bold')

plt.xticks(x, metrics)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Model Performance Comparison: LR vs KNN")
plt.legend()
plt.show()

# Plots LR Performance Metrics
plt.figure(figsize=(8, 5))
bars = plt.bar(metrics, lr_scores, color='steelblue')

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height/2,
             f"{height:.4f}", ha='center', va='center', color='white', fontsize=10, fontweight='bold')

plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Logistic Regression Performance Metrics")
plt.show()

# Plots KNN Performance Metrics
plt.figure(figsize=(8, 5))
bars = plt.bar(metrics, knn_scores, color='darkorange')

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height/2,
             f"{height:.4f}", ha='center', va='center', color='white', fontsize=10, fontweight='bold')

plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("KNN Performance Metrics (k=3)")
plt.show()
