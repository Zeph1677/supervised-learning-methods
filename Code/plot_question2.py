import numpy as np
import matplotlib.pyplot as plt

# Load saved data
data = np.load('e:\\vscode\\STAT3006-A1\\question2_data.npz')
k_values = data['k_values']
test_errors = data['test_errors']
cv_errors = data['cv_errors']

# Create figure with better styling
plt.figure(figsize=(10, 6))

# Plot both curves
plt.plot(k_values, test_errors, 'b-', linewidth=2, label='Test Error', alpha=0.8)
plt.plot(k_values, cv_errors, 'r--', linewidth=2, label='CV Error (5-fold)', alpha=0.8)

# Add markers at the optimal k values
optimal_k_test = np.argmin(test_errors) + 1
optimal_k_cv = np.argmin(cv_errors) + 1
plt.plot(optimal_k_test, test_errors[optimal_k_test - 1], 'bo', markersize=10, label=f'Optimal k (Test)={optimal_k_test}')
plt.plot(optimal_k_cv, cv_errors[optimal_k_cv - 1], 'rs', markersize=10, label=f'Optimal k (CV)={optimal_k_cv}')

# Labels and title
plt.xlabel('k (number of neighbors)', fontsize=12, fontweight='bold')
plt.ylabel('Misclassification Error', fontsize=12, fontweight='bold')
plt.title('k-NN: Test Error vs 5-Fold Cross-Validation Error', fontsize=14, fontweight='bold')
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save figure
plt.savefig('e:\\vscode\\STAT3006-A1\\question2_plot.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'question2_plot.png'")
plt.show()
