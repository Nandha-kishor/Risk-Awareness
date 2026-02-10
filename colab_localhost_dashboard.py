# -*- coding: utf-8 -*-
"""
Deep Ensembles Dashboard - Google Colab with Localhost (ngrok)
==============================================================
Run this in Google Colab to get a public URL for your dashboard!

Instructions:
1. Copy this entire code to a Google Colab cell
2. Run the cell
3. Click the ngrok URL that appears to open the dashboard
"""

#@title Step 1: Install Dependencies
!pip install -q flask pyngrok torch matplotlib scikit-learn

#@title Step 2: Import Libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from flask import Flask, render_template_string, jsonify
from pyngrok import ngrok
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import threading
import warnings
warnings.filterwarnings('ignore')

print("✓ All libraries imported!")

#@title Step 3: Define Model Architecture
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Using device: {device}")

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
            print(f"  Training Member {i+1}/{len(self.members)}...", end=" ")
            h = self._train_one(model, train_loader, val_loader, epochs)
            histories.append(h)
            print(f"Done! Final Acc: {h['acc'][-1]:.4f}")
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
        
        return {'predictions': preds, 'confidence': conf, 'entropy': entropy}

print("✓ Model architecture defined!")

#@title Step 4: Create and Train Model
print("\n" + "="*50)
print("TRAINING DEEP ENSEMBLE")
print("="*50)

# Create dataset
print("\n📊 Creating dataset...")
X, y = make_moons(n_samples=2000, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=32)
print(f"✓ Dataset: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# Train ensemble
print("\n🧠 Training ensemble...")
ensemble = DeepEnsemble(num_members=5)
histories = ensemble.train_all(train_loader, val_loader, epochs=80)

# Get predictions
print("\n📈 Computing predictions with uncertainty...")
X_test_t = torch.FloatTensor(X_test)
results = ensemble.predict_with_uncertainty(X_test_t)
acc = accuracy_score(y_test, results['predictions'])
print(f"✓ Test Accuracy: {acc:.4f}")
print("="*50)

#@title Step 5: Create Flask Dashboard

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#1e1e2e')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_str

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Deep Ensembles Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Inter', sans-serif; background: linear-gradient(135deg, #0f0f1a, #1a1a2e, #16213e); min-height: 100vh; color: #e4e4e7; padding: 2rem; }
        .container { max-width: 1400px; margin: 0 auto; }
        header { text-align: center; margin-bottom: 2rem; padding: 2rem; background: rgba(255,255,255,0.03); border-radius: 20px; border: 1px solid rgba(255,255,255,0.1); }
        h1 { font-size: 2.2rem; background: linear-gradient(135deg, #89b4fa, #cba6f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .subtitle { color: #a1a1aa; margin-top: 0.5rem; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
        .stat { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 1.5rem; text-align: center; }
        .stat-value { font-size: 2rem; font-weight: 700; color: #89b4fa; }
        .stat-label { color: #a1a1aa; font-size: 0.9rem; margin-top: 0.3rem; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(450px, 1fr)); gap: 1.5rem; }
        .card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 1.5rem; }
        .card h3 { color: #cba6f7; margin-bottom: 1rem; font-size: 1rem; }
        .card img { width: 100%; border-radius: 8px; }
        .full { grid-column: 1 / -1; }
        table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
        th, td { padding: 0.8rem; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }
        th { color: #a1a1aa; }
        .highlight { color: #a6e3a1; font-weight: 600; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🧠 Deep Ensembles Dashboard</h1>
            <p class="subtitle">Risk-Aware Decision Making with Uncertainty Quantification</p>
        </header>
        
        <div class="stats">
            <div class="stat"><div class="stat-value">{{ (accuracy * 100) | round(1) }}%</div><div class="stat-label">Test Accuracy</div></div>
            <div class="stat"><div class="stat-value">{{ (confidence * 100) | round(1) }}%</div><div class="stat-label">Mean Confidence</div></div>
            <div class="stat"><div class="stat-value">{{ entropy | round(3) }}</div><div class="stat-label">Mean Entropy</div></div>
            <div class="stat"><div class="stat-value">{{ (acc_80 * 100) | round(1) }}%</div><div class="stat-label">Accuracy @ 80%</div></div>
        </div>
        
        <div class="grid">
            <div class="card"><h3>📈 Training Progress</h3><img src="data:image/png;base64,{{ plot_training }}"></div>
            <div class="card"><h3>📊 Uncertainty Distribution</h3><img src="data:image/png;base64,{{ plot_uncertainty }}"></div>
            <div class="card full"><h3>🗺️ Decision Boundary & Uncertainty Heatmap</h3><img src="data:image/png;base64,{{ plot_boundary }}"></div>
            <div class="card"><h3>📉 Accuracy-Coverage Trade-off</h3><img src="data:image/png;base64,{{ plot_coverage }}"></div>
            <div class="card"><h3>🎯 Rejected Samples (80% Coverage)</h3><img src="data:image/png;base64,{{ plot_rejected }}"></div>
            <div class="card full">
                <h3>📊 Selective Prediction Results</h3>
                <table>
                    <tr><th>Coverage</th><th>Samples</th><th>Accuracy</th></tr>
                    {% for row in selective %}
                    <tr><td>{{ (row.coverage * 100) | int }}%</td><td>{{ row.samples }}</td><td class="highlight">{{ (row.accuracy * 100) | round(2) }}%</td></tr>
                    {% endfor %}
                </table>
            </div>
        </div>
    </div>
</body>
</html>
'''

app = Flask(__name__)

@app.route('/')
def index():
    plt.style.use('dark_background')
    
    # Plot 1: Training
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    colors = ['#89b4fa', '#a6e3a1', '#f9e2af', '#f38ba8', '#cba6f7']
    for i, h in enumerate(histories):
        ax.plot(h['acc'], label=f'M{i+1}', color=colors[i], linewidth=2)
    ax.set_title('Validation Accuracy', color='white'); ax.legend(); ax.grid(alpha=0.3)
    plot_training = fig_to_base64(fig)
    
    # Plot 2: Uncertainty
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    correct = results['predictions'] == y_test
    ax.hist(results['entropy'][correct], bins=25, alpha=0.7, label='Correct', color='#a6e3a1')
    ax.hist(results['entropy'][~correct], bins=25, alpha=0.7, label='Incorrect', color='#f38ba8')
    ax.set_title('Uncertainty Distribution', color='white'); ax.legend(); ax.grid(alpha=0.3)
    plot_uncertainty = fig_to_base64(fig)
    
    # Plot 3: Boundary
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()])
    grid_res = ensemble.predict_with_uncertainty(grid)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1e1e2e')
    for ax in axes: ax.set_facecolor('#1e1e2e')
    Z = grid_res['predictions'].reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='white', s=15)
    axes[0].set_title('Decision Boundary', color='white')
    Z_unc = grid_res['entropy'].reshape(xx.shape)
    im = axes[1].contourf(xx, yy, Z_unc, levels=20, cmap='magma')
    axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='white', s=15)
    axes[1].set_title('Uncertainty Heatmap', color='white')
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plot_boundary = fig_to_base64(fig)
    
    # Plot 4: Coverage
    sorted_idx = np.argsort(results['entropy'])
    coverages, accuracies = [], []
    for cov in np.linspace(0.1, 1.0, 50):
        n = int(len(results['predictions']) * cov)
        idx = sorted_idx[:n]
        a = accuracy_score(y_test[idx], results['predictions'][idx])
        coverages.append(cov); accuracies.append(a)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    ax.plot(coverages, accuracies, color='#89b4fa', linewidth=3)
    ax.fill_between(coverages, accuracies, alpha=0.3, color='#89b4fa')
    ax.axhline(y=acc, color='#f38ba8', linestyle='--')
    ax.set_title('Accuracy-Coverage Trade-off', color='white'); ax.grid(alpha=0.3)
    plot_coverage = fig_to_base64(fig)
    
    # Plot 5: Rejected
    threshold = np.percentile(results['entropy'], 80)
    accepted = results['entropy'] <= threshold
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    ax.scatter(X_test[~accepted, 0], X_test[~accepted, 1], c='#6c7086', marker='x', s=80, label=f'Rejected')
    ax.scatter(X_test[accepted, 0], X_test[accepted, 1], c=y_test[accepted], cmap='coolwarm', edgecolors='white', s=60)
    ax.set_title('Risk-Aware Decisions (80%)', color='white'); ax.legend(); ax.grid(alpha=0.3)
    plot_rejected = fig_to_base64(fig)
    
    # Selective results
    selective = []
    for cov in [1.0, 0.9, 0.8, 0.7, 0.6]:
        th = np.percentile(results['entropy'], cov * 100)
        mask = results['entropy'] <= th
        if mask.sum() > 0:
            sel_acc = accuracy_score(y_test[mask], results['predictions'][mask])
            selective.append({'coverage': cov, 'samples': int(mask.sum()), 'accuracy': sel_acc})
    
    acc_80 = selective[2]['accuracy'] if len(selective) > 2 else acc
    
    return render_template_string(HTML_TEMPLATE,
        accuracy=acc,
        confidence=results['confidence'].mean(),
        entropy=results['entropy'].mean(),
        acc_80=acc_80,
        plot_training=plot_training,
        plot_uncertainty=plot_uncertainty,
        plot_boundary=plot_boundary,
        plot_coverage=plot_coverage,
        plot_rejected=plot_rejected,
        selective=selective
    )

#@title Step 6: Start Server with ngrok
print("\n" + "="*50)
print("🚀 STARTING DASHBOARD SERVER")
print("="*50)

# Start ngrok tunnel
public_url = ngrok.connect(5000)
print(f"\n✅ Dashboard is live!")
print(f"\n🌐 Open this URL in your browser:")
print(f"\n   {public_url}")
print(f"\n" + "="*50)

# Run Flask
app.run(port=5000)
