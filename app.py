# -*- coding: utf-8 -*-
"""
Deep Ensembles Dashboard - Flask Localhost Application
Run: python app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, jsonify
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Set seeds
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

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
    
    def train_all(self, train_loader, val_loader, epochs=80):
        histories = []
        for i, model in enumerate(self.members):
            print(f"Training Member {i+1}/{len(self.members)}...")
            h = self._train_one(model, train_loader, val_loader, epochs)
            histories.append(h)
        return histories
    
    def _train_one(self, model, train_loader, val_loader, epochs):
        opt = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        hist = {'loss': [], 'acc': []}
        
        for epoch in range(epochs):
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

# ============================================================================
# GLOBAL VARIABLES
# ============================================================================
ensemble = None
X, y = None, None
X_test, y_test = None, None
results = None
histories = None

def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#1e1e2e')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_str

def train_model():
    """Train the ensemble model."""
    global ensemble, X, y, X_test, y_test, results, histories
    
    print("Creating dataset...")
    X, y = make_moons(n_samples=2000, noise=0.25, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=32)
    
    print("Training ensemble...")
    ensemble = DeepEnsemble(num_members=5)
    histories = ensemble.train_all(train_loader, val_loader, epochs=80)
    
    print("Getting predictions...")
    X_test_t = torch.FloatTensor(X_test)
    results = ensemble.predict_with_uncertainty(X_test_t)
    
    print("Training complete!")

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/train')
def api_train():
    train_model()
    acc = accuracy_score(y_test, results['predictions'])
    return jsonify({
        'status': 'success',
        'accuracy': float(acc),
        'mean_confidence': float(results['confidence'].mean()),
        'mean_entropy': float(results['entropy'].mean())
    })

@app.route('/api/results')
def api_results():
    if results is None:
        return jsonify({'status': 'not_trained'})
    
    acc = accuracy_score(y_test, results['predictions'])
    
    # Selective prediction results
    selective = []
    for cov in [1.0, 0.9, 0.8, 0.7, 0.6]:
        threshold = np.percentile(results['entropy'], cov * 100)
        mask = results['entropy'] <= threshold
        if mask.sum() > 0:
            sel_acc = accuracy_score(y_test[mask], results['predictions'][mask])
            selective.append({'coverage': cov, 'samples': int(mask.sum()), 'accuracy': float(sel_acc)})
    
    return jsonify({
        'status': 'success',
        'accuracy': float(acc),
        'mean_confidence': float(results['confidence'].mean()),
        'mean_entropy': float(results['entropy'].mean()),
        'selective': selective
    })

@app.route('/api/plot/training')
def plot_training():
    if histories is None:
        return jsonify({'status': 'not_trained'})
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    
    colors = ['#89b4fa', '#a6e3a1', '#f9e2af', '#f38ba8', '#cba6f7']
    for i, h in enumerate(histories):
        ax.plot(h['acc'], label=f'Member {i+1}', color=colors[i], linewidth=2)
    
    ax.set_title('Validation Accuracy During Training', fontsize=14, fontweight='bold', color='white')
    ax.set_xlabel('Epoch', color='white')
    ax.set_ylabel('Accuracy', color='white')
    ax.legend(facecolor='#313244', edgecolor='#45475a')
    ax.grid(alpha=0.3, color='#45475a')
    ax.tick_params(colors='white')
    
    return jsonify({'image': fig_to_base64(fig)})

@app.route('/api/plot/uncertainty')
def plot_uncertainty():
    if results is None:
        return jsonify({'status': 'not_trained'})
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    
    correct = results['predictions'] == y_test
    ax.hist(results['entropy'][correct], bins=25, alpha=0.7, label='Correct', color='#a6e3a1')
    ax.hist(results['entropy'][~correct], bins=25, alpha=0.7, label='Incorrect', color='#f38ba8')
    
    ax.set_title('Uncertainty: Correct vs Incorrect', fontsize=14, fontweight='bold', color='white')
    ax.set_xlabel('Predictive Entropy', color='white')
    ax.legend(facecolor='#313244', edgecolor='#45475a')
    ax.grid(alpha=0.3, color='#45475a')
    ax.tick_params(colors='white')
    
    return jsonify({'image': fig_to_base64(fig)})

@app.route('/api/plot/boundary')
def plot_boundary():
    if ensemble is None:
        return jsonify({'status': 'not_trained'})
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1e1e2e')
    
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()])
    grid_results = ensemble.predict_with_uncertainty(grid)
    
    for ax in axes:
        ax.set_facecolor('#1e1e2e')
        ax.tick_params(colors='white')
    
    Z = grid_results['predictions'].reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='white', s=20)
    axes[0].set_title('Decision Boundary', fontsize=14, fontweight='bold', color='white')
    
    Z_unc = grid_results['entropy'].reshape(xx.shape)
    im = axes[1].contourf(xx, yy, Z_unc, levels=20, cmap='magma')
    axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='white', s=20)
    axes[1].set_title('Uncertainty Heatmap', fontsize=14, fontweight='bold', color='white')
    cbar = plt.colorbar(im, ax=axes[1])
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    return jsonify({'image': fig_to_base64(fig)})

@app.route('/api/plot/coverage')
def plot_coverage():
    if results is None:
        return jsonify({'status': 'not_trained'})
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    
    sorted_idx = np.argsort(results['entropy'])
    coverages, accuracies = [], []
    for cov in np.linspace(0.1, 1.0, 50):
        n = int(len(results['predictions']) * cov)
        idx = sorted_idx[:n]
        acc = accuracy_score(y_test[idx], results['predictions'][idx])
        coverages.append(cov)
        accuracies.append(acc)
    
    ax.plot(coverages, accuracies, color='#89b4fa', linewidth=3, marker='o', markersize=4)
    ax.fill_between(coverages, accuracies, alpha=0.3, color='#89b4fa')
    ax.axhline(y=accuracies[-1], color='#f38ba8', linestyle='--', linewidth=2, label=f'Full: {accuracies[-1]:.3f}')
    
    ax.set_xlabel('Coverage', fontsize=12, color='white')
    ax.set_ylabel('Accuracy', fontsize=12, color='white')
    ax.set_title('Accuracy-Coverage Trade-off', fontsize=14, fontweight='bold', color='white')
    ax.legend(facecolor='#313244', edgecolor='#45475a')
    ax.grid(alpha=0.3, color='#45475a')
    ax.tick_params(colors='white')
    
    return jsonify({'image': fig_to_base64(fig)})

@app.route('/api/plot/rejected')
def plot_rejected():
    if results is None:
        return jsonify({'status': 'not_trained'})
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    
    threshold = np.percentile(results['entropy'], 80)
    accepted = results['entropy'] <= threshold
    
    ax.scatter(X_test[~accepted, 0], X_test[~accepted, 1], c='#6c7086', marker='x', s=100, alpha=0.8, label=f'Rejected ({(~accepted).sum()})')
    scatter = ax.scatter(X_test[accepted, 0], X_test[accepted, 1], c=y_test[accepted], cmap='coolwarm', edgecolors='white', s=80, label=f'Accepted ({accepted.sum()})')
    
    ax.set_title(f'Risk-Aware Decisions (80% Coverage)', fontsize=14, fontweight='bold', color='white')
    ax.legend(facecolor='#313244', edgecolor='#45475a')
    ax.grid(alpha=0.3, color='#45475a')
    ax.tick_params(colors='white')
    
    return jsonify({'image': fig_to_base64(fig)})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Deep Ensembles Dashboard")
    print("="*50)
    print("\nStarting server...")
    print("Open: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
