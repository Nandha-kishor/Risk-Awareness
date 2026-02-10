```
Deep Ensembles Project Structure
=================================

ensemble/
├── 📂 .vscode/                       # VS Code workspace configuration
│   ├── settings.json                 # Python interpreter, formatting, linting
│   ├── launch.json                   # Debug configurations
│   ├── tasks.json                    # Automated tasks
│   └── extensions.json               # Recommended extensions
│
├── 📂 templates/                     # Flask HTML templates
│   └── index.html                    # Dashboard UI
│
├── 📂 venv/                          # Virtual environment (created by setup.bat)
│   ├── Scripts/                      # Activation scripts and executables
│   ├── Lib/                          # Python packages
│   └── include/                      # Header files
│
├── 🐍 app.py                         # ⭐ MAIN APPLICATION - Use this!
│   └── Flask web app with interactive dashboard
│       - API endpoints for training and visualization
│       - Runs on http://127.0.0.1:5000
│
├── 🐍 deep_ensembles_risk_aware.py   # Standalone training script
│   └── Complete implementation with visualization
│       - Can run independently
│       - Good for batch experiments
│
├── 🐍 colab_localhost_dashboard.py   # 📋 Legacy - Colab version with ngrok
│   └── Original Colab notebook export
│       - Contains Colab magic commands
│       - Don't use in VS Code
│
├── 🐍 deep_ensembles_colab.py        # 📋 Legacy - Colab version
│   └── Simplified Colab implementation
│       - Reference only
│
├── 📝 requirements.txt                # Python dependencies
│   └── Flask, PyTorch, scikit-learn, matplotlib, etc.
│
├── 📝 README.md                       # 📚 Full documentation
│   └── Installation, usage, API reference, troubleshooting
│
├── 📝 QUICKSTART.md                   # 🚀 Quick start guide
│   └── Fast setup and running instructions
│
├── 📝 MIGRATION_COMPLETE.md           # 📘 Migration guide
│   └── Colab to VS Code differences and new features
│
├── 📝 PROJECT_STRUCTURE.md            # 📁 This file
│   └── Visual project structure reference
│
├── 💻 setup.bat                       # 🔧 Windows setup script
│   └── Automated virtual environment creation
│
├── ⚙️ .env.example                    # Environment variables template
│   └── Flask and model configuration
│
├── 🚫 .gitignore                      # Git ignore patterns
│   └── Excludes venv, __pycache__, etc.
│
└── 📦 deep-ensembles.code-workspace   # VS Code workspace file
    └── Double-click to open in VS Code

=================================
File Usage Guide
=================================

🟢 USE THESE:
  ✓ app.py                    - Main Flask application
  ✓ templates/index.html      - Dashboard UI
  ✓ requirements.txt          - Install dependencies
  ✓ setup.bat                 - First-time setup
  ✓ deep-ensembles.code-workspace - Open workspace

📖 READ THESE:
  ✓ README.md                 - Full documentation
  ✓ QUICKSTART.md             - Quick start guide
  ✓ MIGRATION_COMPLETE.md     - Migration summary

🔄 OPTIONAL:
  ✓ deep_ensembles_risk_aware.py - Standalone script
  ✓ .env.example              - Configuration template

🔴 DON'T USE (Legacy Colab files):
  ✗ colab_localhost_dashboard.py
  ✗ deep_ensembles_colab.py

=================================
Quick Commands
=================================

🔧 Setup (first time only):
   > Double-click setup.bat
     OR
   > python -m venv venv
   > venv\Scripts\activate
   > pip install -r requirements.txt

▶️ Run the app:
   > python app.py
     OR
   > Press F5 in VS Code

🧪 Train standalone:
   > python deep_ensembles_risk_aware.py

🧹 Clean cache:
   > Ctrl+Shift+P → "Run Task" → "Clean Python Cache"

=================================
VS Code Features
=================================

⚡ Keyboard Shortcuts:
   F5                 - Start debugging
   Ctrl+Shift+B       - Run build task (Flask app)
   Ctrl+Shift+P       - Command palette
   Ctrl+`             - Toggle terminal
   Ctrl+Shift+D       - Debug panel
   Ctrl+Shift+E       - Explorer panel

🎯 Debug Features:
   - Set breakpoints (click left of line number)
   - Step through code (F10, F11)
   - Inspect variables
   - Debug console

📋 Tasks (Ctrl+Shift+P → "Run Task"):
   - Setup Virtual Environment
   - Install Dependencies
   - Run Flask App
   - Train Deep Ensembles
   - Clean Python Cache

🔌 Recommended Extensions:
   - Python (Microsoft)
   - Pylance (Microsoft)
   - Python Debugger (Microsoft)
   - Jupyter (Microsoft)

=================================
Browser Endpoints
=================================

After running app.py, visit:

🌐 http://127.0.0.1:5000/

API Endpoints:
  GET  /                      - Dashboard
  GET  /api/train             - Train model
  GET  /api/results           - Get results
  GET  /api/plot/training     - Training plot
  GET  /api/plot/uncertainty  - Uncertainty plot
  GET  /api/plot/boundary     - Decision boundary plot
  GET  /api/plot/coverage     - Coverage plot
  GET  /api/plot/rejected     - Rejected samples plot

=================================
```
