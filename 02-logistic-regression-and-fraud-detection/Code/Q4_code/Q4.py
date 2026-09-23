from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, log_loss, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

base_dir = Path(__file__).resolve().parent

# Load dataset
dataset_url = 'https://www.openml.org/data/download/1673544/phpKo8OWT'
response = urlopen(dataset_url)
raw_chunks = []
while True:
    chunk = response.read(1024 * 1024)
    if not chunk:
        break
    raw_chunks.append(chunk)
raw_data = b''.join(raw_chunks)
dataset, _ = arff.loadarff(StringIO(raw_data.decode('utf-8')))
data = pd.DataFrame(dataset)

# # Load dataset (local CSV first, ARFF as fallback)
# base_dir = Path(__file__).resolve().parent
# csv_file = base_dir / 'Q4_data.csv'
# arff_file = base_dir / 'Q4_data.arff'

# if csv_file.exists():
#     data = pd.read_csv(csv_file)
# else:
#     with open(arff_file, 'rb') as response:
#         raw_chunks = []
#         while True:
#             chunk = response.read(1024 * 1024)
#             if not chunk:
#                 break
#             raw_chunks.append(chunk)
#     raw_data = b''.join(raw_chunks)
#     dataset, _ = arff.loadarff(StringIO(raw_data.decode('utf-8')))
#     data = pd.DataFrame(dataset)

data['Class'] = data['Class'].apply(lambda value: int(value.decode('utf-8')) if isinstance(value, bytes) else int(value))
X = data.drop(columns=['Class'])
y = data['Class']

# Preprocessing
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Model training
# Calculate class weights for GBC (doesn't have class_weight parameter)
from sklearn.utils.class_weight import compute_sample_weight
models = {
    'LR': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'kNN': KNeighborsClassifier(n_neighbors=5),
    'RF': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    'GBC': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
}

results = {}
# Compute sample weights for handling class imbalance
sample_weights = compute_sample_weight('balanced', y_train)

for name, model in models.items():
    if name == 'GBC':
        # GBC accepts sample_weight parameter
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'ROC_AUC': roc_auc_score(y_test, y_proba),
        'Log_Loss': log_loss(y_test, y_proba)
    }

# Print results
print("=" * 60)
print("Model Performance Comparison (Test Set)")
print("=" * 60)
results_df = pd.DataFrame(results).T
print(results_df.to_string())
print("=" * 60)

# Visualisation: ROC curves
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in models.items():
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', linewidth=2)

ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves: Fraud Detection Models (with Class Imbalance Handling)')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(base_dir / 'Q4_roc_curves.png', dpi=300)
plt.show()
print(f"ROC curves saved to {base_dir / 'Q4_roc_curves.png'}")