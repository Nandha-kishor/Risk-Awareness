# 🧠 Deep Ensembles for Risk-Aware Decision Making

A Flask-based interactive dashboard for visualizing Deep Ensemble models with uncertainty quantification and risk-aware decision making.

## 📋 Features

- **Deep Ensemble Training**: Train multiple neural network models with different initializations
- **Uncertainty Quantification**: Measure prediction uncertainty using ensemble variance
- **Risk-Aware Decisions**: Reject high-uncertainty predictions to improve accuracy
- **Interactive Dashboard**: Real-time visualization of model performance
- **Accuracy-Coverage Trade-off**: Analyze the relationship between coverage and accuracy

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Open this folder in VS Code**:
   ```bash
   cd c:\Users\DELL\Desktop\ensemble
   code .
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://127.0.0.1:5000
   ```

3. **Click "Train Model"** in the dashboard to start training the ensemble

## 📁 Project Structure

```
ensemble/
├── app.py                          # Main Flask application
├── deep_ensembles_risk_aware.py    # Standalone deep ensemble implementation
├── deep_ensembles_colab.py         # Original Colab notebook version
├── colab_localhost_dashboard.py    # Colab version with ngrok
├── templates/
│   └── index.html                  # Dashboard HTML template
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── .vscode/                        # VS Code settings
    ├── settings.json               # Workspace settings
    ├── launch.json                 # Debug configurations
    └── extensions.json             # Recommended extensions
```

## 🎯 Usage

### Training the Model

The application trains a Deep Ensemble of 5 neural networks on the "two moons" dataset:
- Each model has 2 hidden layers (64 and 32 neurons)
- Trained for 80 epochs with batch normalization and dropout
- Uses different random seeds for diversity

### Dashboard Visualizations

1. **Training Progress**: Validation accuracy curves for each ensemble member
2. **Uncertainty Distribution**: Histogram of prediction entropy (correct vs incorrect)
3. **Decision Boundary**: Classification regions learned by the ensemble
4. **Uncertainty Heatmap**: Spatial distribution of prediction uncertainty
5. **Accuracy-Coverage Trade-off**: How accuracy improves when rejecting uncertain predictions
6. **Rejected Samples**: Visual representation of accepted vs rejected predictions

### API Endpoints

- `GET /` - Main dashboard
- `GET /api/train` - Train the ensemble model
- `GET /api/results` - Get training results and metrics
- `GET /api/plot/training` - Training progress plot
- `GET /api/plot/uncertainty` - Uncertainty distribution plot
- `GET /api/plot/boundary` - Decision boundary plot
- `GET /api/plot/coverage` - Coverage-accuracy trade-off plot
- `GET /api/plot/rejected` - Rejected samples visualization

## 🛠️ Development

### Debugging in VS Code

1. Open the **Run and Debug** panel (Ctrl+Shift+D)
2. Select **"Python: Flask"** configuration
3. Press **F5** to start debugging

### Recommended VS Code Extensions

- Python (Microsoft)
- Pylance (Microsoft)
- Python Debugger (Microsoft)
- Jupyter (Microsoft) - for notebook files

## 📊 Model Details

### Architecture
- **Input**: 2D feature space
- **Hidden Layers**: 64 → 32 neurons with BatchNorm + ReLU + Dropout(0.2)
- **Output**: 2 classes (binary classification)
- **Ensemble Size**: 5 members

### Uncertainty Metrics
- **Predictive Entropy**: `H(y|x) = -Σ p(y|x) log p(y|x)`
- **Confidence**: Maximum predicted probability
- **Ensemble Variance**: Disagreement between ensemble members

### Risk-Aware Rejection
Predictions with high uncertainty can be rejected to improve overall accuracy:
- **80% Coverage**: Keep only the 80% most confident predictions
- **Trade-off**: Higher accuracy on accepted samples vs lower coverage

## 🔧 Troubleshooting

### Port Already in Use
If port 5000 is already in use, modify `app.py`:
```python
app.run(debug=True, port=5001)  # Use a different port
```

### CUDA Not Available
The application automatically detects if CUDA is available. If you have a GPU but it's not detected:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Import Errors
Make sure the virtual environment is activated and dependencies are installed:
```bash
pip install -r requirements.txt --upgrade
```

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📧 Contact

For questions or feedback, please open an issue in the repository.
