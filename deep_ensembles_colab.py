# -*- coding: utf-8 -*-
"""
Deep Ensembles for Risk-Aware Decision Making - Google Colab Version
=====================================================================
Copy this ENTIRE code into a Google Colab cell and run it.
It will display all visualizations inline and show training progress.
"""

#@title 1. Install Dependencies and Import Libraries
!pip install -q torch torchvision matplotlib seaborn scikit-learn tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm.notebook import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set seeds
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Using device: {device}")

#@title 2. Define Neural Network Architecture
class EnsembleMember(nn.Module):
    def __init__(self, input_dim=2, hidden_dims=[64, 32], num_classes=2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

class DeepEnsemble:
    def __init__(self, num_members=5, input_dim=2):
        self.members = []
        for i in range(num_members):
            torch.manual_seed(42 + i*100)
            m = EnsembleMember(input_dim).to(device)
            self.members.append(m)
        print(f"✓ Created {num_members} ensemble members")
    
    def train_all(self, train_loader, val_loader, epochs=100):
        histories = []
        for i, model in enumerate(self.members):
            print(f"\nTraining Member {i+1}/{len(self.members)}")
            h = self._train_one(model, train_loader, val_loader, epochs)
            histories.append(h)
        return histories
    
    def _train_one(self, model, train_loader, val_loader, epochs):
        opt = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        hist = {'loss': [], 'acc': []}
        
        for epoch in tqdm(range(epochs), desc="Training"):
            model.train()
            for X, y in train_loader:
                X, y = X.to(device), y.to(device)
                opt.zero_grad()
                loss = criterion(model(X), y)
                loss.backward()
                opt.step()
            
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for X, y in val_loader:
                    X, y = X.to(device), y.to(device)
                    pred = model(X).argmax(1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)
            hist['acc'].append(correct/total)
        return hist
    
    def predict_with_uncertainty(self, X):
        X = X.to(device)
        all_probs = []
        for m in self.members:
            m.eval()
            with torch.no_grad():
                probs = torch.softmax(m(X), dim=1).cpu().numpy()
            all_probs.append(probs)
        all_probs = np.array(all_probs)
        
        mean_probs = np.mean(all_probs, axis=0)
        entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-10), axis=1)
        preds = np.argmax(mean_probs, axis=1)
        conf = np.max(mean_probs, axis=1)
        
        return {'predictions': preds, 'confidence': conf, 'entropy': entropy, 'probs': mean_probs}

#@title 3. Create Dataset
print("Creating dataset...")
X, y = make_moons(n_samples=2000, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=32)
print(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

#@title 4. Train Deep Ensemble
ensemble = DeepEnsemble(num_members=5)
histories = ensemble.train_all(train_loader, val_loader, epochs=80)

#@title 5. Plot Training Progress
plt.figure(figsize=(10, 4))
for i, h in enumerate(histories):
    plt.plot(h['acc'], label=f'Member {i+1}', alpha=0.7)
plt.title('Validation Accuracy During Training', fontsize=14, fontweight='bold')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(alpha=0.3)
plt.show()

#@title 6. Get Predictions with Uncertainty
X_test_t = torch.FloatTensor(X_test)
results = ensemble.predict_with_uncertainty(X_test_t)
acc = accuracy_score(y_test, results['predictions'])
print(f"\n{'='*50}")
print(f"TEST RESULTS (Full Coverage)")
print(f"{'='*50}")
print(f"Accuracy: {acc:.4f}")
print(f"Mean Confidence: {results['confidence'].mean():.4f}")
print(f"Mean Entropy: {results['entropy'].mean():.4f}")

#@title 7. Visualize Uncertainty Distribution
fig, ax = plt.subplots(figsize=(10, 5))
correct = results['predictions'] == y_test
ax.hist(results['entropy'][correct], bins=25, alpha=0.6, label='Correct', color='green')
ax.hist(results['entropy'][~correct], bins=25, alpha=0.6, label='Incorrect', color='red')
ax.set_title('Uncertainty Distribution: Correct vs Incorrect Predictions', fontsize=14, fontweight='bold')
ax.set_xlabel('Predictive Entropy (Uncertainty)'); ax.legend(); ax.grid(alpha=0.3)
plt.show()

#@title 8. Decision Boundary with Uncertainty Heatmap
h = 0.05
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
grid = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()])
grid_results = ensemble.predict_with_uncertainty(grid)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Decision boundary
Z = grid_results['predictions'].reshape(xx.shape)
axes[0].contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='k', s=30)
axes[0].set_title('Decision Boundary', fontsize=14, fontweight='bold')

# Uncertainty heatmap
Z_unc = grid_results['entropy'].reshape(xx.shape)
im = axes[1].contourf(xx, yy, Z_unc, levels=20, cmap='hot')
axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='white', s=30)
axes[1].set_title('Uncertainty Heatmap', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axes[1], label='Entropy')
plt.tight_layout()
plt.show()

#@title 9. Accuracy-Coverage Trade-off
def compute_acc_coverage(preds, uncertainty, y_true):
    sorted_idx = np.argsort(uncertainty)
    coverages, accuracies = [], []
    for cov in np.linspace(0.1, 1.0, 50):
        n = int(len(preds) * cov)
        idx = sorted_idx[:n]
        acc = accuracy_score(y_true[idx], preds[idx])
        coverages.append(cov)
        accuracies.append(acc)
    return np.array(coverages), np.array(accuracies)

coverages, accuracies = compute_acc_coverage(results['predictions'], results['entropy'], y_test)

plt.figure(figsize=(10, 6))
plt.plot(coverages, accuracies, 'b-o', linewidth=2, markersize=4)
plt.fill_between(coverages, accuracies, alpha=0.3)
plt.axhline(y=acc, color='r', linestyle='--', label=f'Full Coverage: {acc:.3f}')
plt.xlabel('Coverage (Fraction of Predictions Made)', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Accuracy-Coverage Trade-off\n(Reject High-Uncertainty Predictions)', fontsize=14, fontweight='bold')
plt.legend(); plt.grid(alpha=0.3)
plt.show()

#@title 10. Selective Prediction Results
print(f"\n{'='*60}")
print("SELECTIVE PREDICTION RESULTS")
print(f"{'='*60}")
print(f"{'Coverage':<15} {'Samples Kept':<15} {'Accuracy':<15}")
print("-"*60)

for cov_target in [1.0, 0.9, 0.8, 0.7, 0.6]:
    threshold = np.percentile(results['entropy'], cov_target * 100)
    mask = results['entropy'] <= threshold
    if mask.sum() > 0:
        sel_acc = accuracy_score(y_test[mask], results['predictions'][mask])
        print(f"{cov_target*100:.0f}%{'':<12} {mask.sum():<15} {sel_acc:.4f}")

#@title 11. Visualize Rejected Samples (80% Coverage)
threshold_80 = np.percentile(results['entropy'], 80)
accepted = results['entropy'] <= threshold_80

plt.figure(figsize=(10, 8))
plt.scatter(X_test[~accepted, 0], X_test[~accepted, 1], c='gray', marker='x', s=100, alpha=0.7, label=f'Rejected ({(~accepted).sum()})')
plt.scatter(X_test[accepted, 0], X_test[accepted, 1], c=y_test[accepted], cmap='RdYlBu', edgecolors='k', s=80, label=f'Accepted ({accepted.sum()})')
plt.title(f'Risk-Aware Decision Making (80% Coverage)\nRejected {(~accepted).sum()} uncertain samples', fontsize=14, fontweight='bold')
plt.xlabel('Feature 1'); plt.ylabel('Feature 2'); plt.legend(); plt.grid(alpha=0.3)
plt.show()

#@title 12. Final Summary
print("\n" + "="*60)
print("🎯 SUMMARY: RISK-AWARE DECISION MAKING BENEFITS")
print("="*60)

full_acc = accuracy_score(y_test, results['predictions'])
acc_80 = accuracy_score(y_test[accepted], results['predictions'][accepted])

print(f"\n• Full Coverage (100%): Accuracy = {full_acc:.4f}")
print(f"• Selective (80% Coverage): Accuracy = {acc_80:.4f}")
print(f"• Accuracy Improvement: +{(acc_80 - full_acc)*100:.2f}%")
print(f"• Samples Rejected: {(~accepted).sum()} ({(1-accepted.mean())*100:.1f}%)")
print(f"\n✅ The system successfully identifies and rejects high-risk predictions!")
print("✅ Accuracy improves significantly with selective prediction!")
