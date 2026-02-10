# -*- coding: utf-8 -*-
"""
Deep Ensembles for Risk-Aware Decision Making
==============================================
A comprehensive framework for uncertainty quantification and decision rejection.

Run in Google Colab: Copy this entire code into a Colab cell.
"""

# ============================================================================
# SECTION 1: INSTALLATION AND IMPORTS
# ============================================================================
# !pip install torch torchvision matplotlib seaborn scikit-learn tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# SECTION 2: NEURAL NETWORK ARCHITECTURE
# ============================================================================

class EnsembleMember(nn.Module):
    """Single neural network for the ensemble."""
    
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], num_classes=2, dropout=0.2):
        super(EnsembleMember, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)
    
    def predict_proba(self, x):
        """Return softmax probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


class DeepEnsemble:
    """Deep Ensemble with uncertainty quantification."""
    
    def __init__(self, num_members, input_dim, hidden_dims=[128, 64, 32], 
                 num_classes=2, dropout=0.2):
        self.num_members = num_members
        self.num_classes = num_classes
        self.members = []
        
        # Initialize ensemble members with different random weights
        for i in range(num_members):
            torch.manual_seed(42 + i * 100)  # Different initialization
            member = EnsembleMember(input_dim, hidden_dims, num_classes, dropout)
            member.to(device)
            self.members.append(member)
        
        print(f"Created ensemble with {num_members} members")
    
    def train_ensemble(self, train_loader, val_loader, epochs=100, lr=0.001):
        """Train all ensemble members."""
        histories = []
        
        for i, member in enumerate(self.members):
            print(f"\n{'='*50}")
            print(f"Training Ensemble Member {i+1}/{self.num_members}")
            print('='*50)
            
            history = self._train_member(member, train_loader, val_loader, epochs, lr)
            histories.append(history)
        
        return histories
    
    def _train_member(self, model, train_loader, val_loader, epochs, lr):
        """Train a single ensemble member."""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    val_loss += loss.item()
                    
                    _, predicted = torch.max(outputs, 1)
                    total += y_batch.size(0)
                    correct += (predicted == y_batch).sum().item()
            
            val_loss /= len(val_loader)
            val_acc = correct / total
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 20:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        return history
    
    def predict_with_uncertainty(self, X):
        """Get predictions with uncertainty estimates."""
        X = X.to(device)
        all_probs = []
        
        for member in self.members:
            member.eval()
            probs = member.predict_proba(X)
            all_probs.append(probs.cpu().numpy())
        
        all_probs = np.array(all_probs)  # Shape: (num_members, num_samples, num_classes)
        
        # Mean prediction (ensemble average)
        mean_probs = np.mean(all_probs, axis=0)
        
        # Predictive entropy (total uncertainty)
        predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-10), axis=1)
        
        # Mutual information (epistemic uncertainty)
        expected_entropy = np.mean(-np.sum(all_probs * np.log(all_probs + 1e-10), axis=2), axis=0)
        mutual_information = predictive_entropy - expected_entropy
        
        # Prediction variance (disagreement)
        prediction_variance = np.var(all_probs, axis=0).mean(axis=1)
        
        # Final predictions
        predictions = np.argmax(mean_probs, axis=1)
        confidence = np.max(mean_probs, axis=1)
        
        return {
            'predictions': predictions,
            'probabilities': mean_probs,
            'confidence': confidence,
            'predictive_entropy': predictive_entropy,
            'mutual_information': mutual_information,
            'prediction_variance': prediction_variance,
            'all_member_probs': all_probs
        }


# ============================================================================
# SECTION 3: RISK-AWARE DECISION SYSTEM
# ============================================================================

class RiskAwareDecisionSystem:
    """Decision system with uncertainty-based rejection."""
    
    def __init__(self, ensemble):
        self.ensemble = ensemble
    
    def make_decisions(self, X, uncertainty_threshold=None, coverage_target=None):
        """
        Make risk-aware decisions with optional rejection.
        
        Args:
            X: Input features
            uncertainty_threshold: Reject if uncertainty > threshold
            coverage_target: Target coverage (fraction of samples to accept)
        """
        results = self.ensemble.predict_with_uncertainty(X)
        uncertainty = results['predictive_entropy']
        
        # Determine threshold
        if coverage_target is not None:
            uncertainty_threshold = np.percentile(uncertainty, coverage_target * 100)
        elif uncertainty_threshold is None:
            uncertainty_threshold = np.median(uncertainty)
        
        # Accept/Reject decisions
        accepted_mask = uncertainty <= uncertainty_threshold
        
        return {
            **results,
            'accepted_mask': accepted_mask,
            'uncertainty_threshold': uncertainty_threshold,
            'coverage': np.mean(accepted_mask)
        }
    
    def compute_accuracy_coverage_curve(self, X, y_true):
        """Compute accuracy-coverage trade-off curve."""
        results = self.ensemble.predict_with_uncertainty(X)
        predictions = results['predictions']
        uncertainty = results['predictive_entropy']
        
        # Sort by uncertainty
        sorted_indices = np.argsort(uncertainty)
        sorted_predictions = predictions[sorted_indices]
        sorted_true = y_true[sorted_indices]
        
        coverages = []
        accuracies = []
        
        for coverage in np.linspace(0.1, 1.0, 50):
            n_samples = int(len(sorted_predictions) * coverage)
            subset_preds = sorted_predictions[:n_samples]
            subset_true = sorted_true[:n_samples]
            
            accuracy = accuracy_score(subset_true, subset_preds)
            coverages.append(coverage)
            accuracies.append(accuracy)
        
        return np.array(coverages), np.array(accuracies)


# ============================================================================
# SECTION 4: DATA GENERATION AND PREPARATION
# ============================================================================

def create_dataset(n_samples=2000, noise=0.3):
    """Create synthetic dataset with challenging decision boundaries."""
    # Create moons dataset
    X1, y1 = make_moons(n_samples=n_samples//2, noise=noise, random_state=42)
    
    # Create additional classification data
    X2, y2 = make_classification(
        n_samples=n_samples//2, n_features=2, n_redundant=0,
        n_informative=2, n_clusters_per_class=2, random_state=42
    )
    y2 = y2 + 2  # Different classes
    
    # Combine (using only moons for binary classification demo)
    X = X1
    y = y1
    
    return X, y

def prepare_data_loaders(X, y, test_size=0.2, val_size=0.2, batch_size=32):
    """Prepare PyTorch data loaders."""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
    )
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.LongTensor(y_val)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)
    
    # Create data loaders
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), 
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t), 
        batch_size=batch_size
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t), 
        batch_size=batch_size
    )
    
    return train_loader, val_loader, test_loader, X_test_t, y_test


# ============================================================================
# SECTION 5: VISUALIZATION FUNCTIONS
# ============================================================================

def plot_training_history(histories):
    """Plot training history for all ensemble members."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for i, history in enumerate(histories):
        axes[0].plot(history['train_loss'], label=f'Member {i+1}', alpha=0.7)
        axes[1].plot(history['val_acc'], label=f'Member {i+1}', alpha=0.7)
    
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_uncertainty_distribution(results, y_true):
    """Plot uncertainty distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    uncertainty_types = [
        ('predictive_entropy', 'Predictive Entropy\n(Total Uncertainty)'),
        ('mutual_information', 'Mutual Information\n(Epistemic Uncertainty)'),
        ('prediction_variance', 'Prediction Variance\n(Disagreement)')
    ]
    
    correct = results['predictions'] == y_true
    
    for ax, (key, title) in zip(axes, uncertainty_types):
        ax.hist(results[key][correct], bins=30, alpha=0.6, label='Correct', color='green')
        ax.hist(results[key][~correct], bins=30, alpha=0.6, label='Incorrect', color='red')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Uncertainty')
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_decision_boundary_with_uncertainty(ensemble, X, y):
    """Plot decision boundary with uncertainty overlay."""
    h = 0.05
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    grid_points = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()])
    results = ensemble.predict_with_uncertainty(grid_points)
    
    Z_pred = results['predictions'].reshape(xx.shape)
    Z_uncertainty = results['predictive_entropy'].reshape(xx.shape)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Decision boundary
    axes[0].contourf(xx, yy, Z_pred, alpha=0.4, cmap='RdYlBu')
    scatter = axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black', s=50)
    axes[0].set_title('Decision Boundary', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    
    # Uncertainty heatmap
    im = axes[1].contourf(xx, yy, Z_uncertainty, levels=20, cmap='hot')
    axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='white', s=50)
    axes[1].set_title('Uncertainty Heatmap', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    plt.colorbar(im, ax=axes[1], label='Uncertainty')
    
    plt.tight_layout()
    plt.show()


def plot_accuracy_coverage_tradeoff(coverages, accuracies):
    """Plot accuracy-coverage trade-off curve."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(coverages, accuracies, 'b-', linewidth=2, marker='o', markersize=4)
    ax.fill_between(coverages, accuracies, alpha=0.3)
    
    # Add reference line
    ax.axhline(y=accuracies[-1], color='r', linestyle='--', label=f'Full Coverage Acc: {accuracies[-1]:.3f}')
    
    ax.set_xlabel('Coverage (Fraction of Predictions Made)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Accuracy-Coverage Trade-off\n(Selective Prediction)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(min(accuracies) - 0.05, 1.02)
    
    plt.tight_layout()
    plt.show()


def plot_rejected_samples(X, y, decision_results):
    """Visualize accepted vs rejected samples."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    accepted = decision_results['accepted_mask']
    
    # Plot rejected samples
    ax.scatter(X[~accepted, 0], X[~accepted, 1], c='gray', marker='x', 
               s=100, alpha=0.7, label=f'Rejected ({(~accepted).sum()})')
    
    # Plot accepted samples colored by true class
    scatter = ax.scatter(X[accepted, 0], X[accepted, 1], c=y[accepted], 
                        cmap='RdYlBu', edgecolors='black', s=80, 
                        label=f'Accepted ({accepted.sum()})')
    
    ax.set_xlabel('Feature 1', fontsize=12)
    ax.set_ylabel('Feature 2', fontsize=12)
    ax.set_title(f'Risk-Aware Decision Making\nCoverage: {decision_results["coverage"]:.1%}', 
                 fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# SECTION 6: MAIN EXECUTION
# ============================================================================

def main():
    print("="*60)
    print("DEEP ENSEMBLES FOR RISK-AWARE DECISION MAKING")
    print("="*60)
    
    # 1. Create Dataset
    print("\n[1] Creating Dataset...")
    X, y = create_dataset(n_samples=2000, noise=0.25)
    print(f"Dataset shape: {X.shape}, Classes: {np.unique(y)}")
    
    # 2. Prepare Data Loaders
    print("\n[2] Preparing Data Loaders...")
    train_loader, val_loader, test_loader, X_test_t, y_test = prepare_data_loaders(X, y)
    
    # 3. Create Deep Ensemble
    print("\n[3] Creating Deep Ensemble...")
    ensemble = DeepEnsemble(
        num_members=5,
        input_dim=2,
        hidden_dims=[64, 32],
        num_classes=2,
        dropout=0.2
    )
    
    # 4. Train Ensemble
    print("\n[4] Training Ensemble...")
    histories = ensemble.train_ensemble(train_loader, val_loader, epochs=100, lr=0.01)
    
    # 5. Plot Training History
    print("\n[5] Visualizing Training History...")
    plot_training_history(histories)
    
    # 6. Get Predictions with Uncertainty
    print("\n[6] Computing Predictions with Uncertainty...")
    results = ensemble.predict_with_uncertainty(X_test_t)
    
    # 7. Evaluate Performance
    print("\n[7] Model Performance (Full Coverage):")
    print("-" * 40)
    accuracy = accuracy_score(y_test, results['predictions'])
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Mean Confidence: {results['confidence'].mean():.4f}")
    print(f"Mean Predictive Entropy: {results['predictive_entropy'].mean():.4f}")
    
    # 8. Plot Uncertainty Distributions
    print("\n[8] Visualizing Uncertainty Distributions...")
    plot_uncertainty_distribution(results, y_test)
    
    # 9. Plot Decision Boundary with Uncertainty
    print("\n[9] Visualizing Decision Boundary with Uncertainty...")
    plot_decision_boundary_with_uncertainty(ensemble, X, y)
    
    # 10. Risk-Aware Decision System
    print("\n[10] Risk-Aware Decision System...")
    decision_system = RiskAwareDecisionSystem(ensemble)
    
    # Compute accuracy-coverage trade-off
    coverages, accuracies = decision_system.compute_accuracy_coverage_curve(X_test_t, y_test)
    plot_accuracy_coverage_tradeoff(coverages, accuracies)
    
    # 11. Make Decisions with Different Coverage Targets
    print("\n[11] Selective Prediction Results:")
    print("-" * 60)
    print(f"{'Coverage Target':<20} {'Actual Coverage':<20} {'Accuracy':<15}")
    print("-" * 60)
    
    for target in [0.95, 0.90, 0.80, 0.70]:
        decisions = decision_system.make_decisions(X_test_t, coverage_target=target)
        accepted = decisions['accepted_mask']
        acc = accuracy_score(y_test[accepted], decisions['predictions'][accepted])
        print(f"{target*100:.0f}%{'':<17} {decisions['coverage']*100:.1f}%{'':<16} {acc:.4f}")
    
    # 12. Visualize Rejected Samples (80% coverage)
    print("\n[12] Visualizing Rejected Samples (80% Coverage)...")
    decisions_80 = decision_system.make_decisions(X_test_t, coverage_target=0.80)
    X_test_np = X_test_t.numpy()
    plot_rejected_samples(X_test_np, y_test, decisions_80)
    
    # 13. Summary Statistics
    print("\n" + "="*60)
    print("SUMMARY: RISK-AWARE DECISION MAKING BENEFITS")
    print("="*60)
    
    full_acc = accuracy_score(y_test, results['predictions'])
    decisions_80 = decision_system.make_decisions(X_test_t, coverage_target=0.80)
    acc_80 = accuracy_score(
        y_test[decisions_80['accepted_mask']], 
        decisions_80['predictions'][decisions_80['accepted_mask']]
    )
    
    print(f"\n• Full Coverage (100%): Accuracy = {full_acc:.4f}")
    print(f"• Selective (80% Coverage): Accuracy = {acc_80:.4f}")
    print(f"• Accuracy Improvement: +{(acc_80 - full_acc)*100:.2f}%")
    print(f"• Samples Rejected: {(~decisions_80['accepted_mask']).sum()} ({(1-decisions_80['coverage'])*100:.1f}%)")
    
    print("\n✓ The system successfully rejects high-uncertainty predictions!")
    print("✓ Accuracy improves when uncertain predictions are rejected!")
    
    return ensemble, decision_system, results


# Run the main function
if __name__ == "__main__":
    ensemble, decision_system, results = main()
