# Quick Start Guide

## Setup (First Time Only)

### Option 1: Automated Setup
Double-click `setup.bat` and wait for it to complete.

### Option 2: Manual Setup
1. Open terminal in VS Code (Ctrl + `)
2. Run these commands:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Application

### Method 1: Using VS Code Tasks (Recommended)
1. Press `Ctrl + Shift + P`
2. Type "Run Task"
3. Select "Run Flask App"

### Method 2: Using Debug Configuration
1. Press `F5` or go to Run and Debug (Ctrl + Shift + D)
2. Select "Python: Flask"
3. Click the green play button

### Method 3: Terminal
```bash
venv\Scripts\activate
python app.py
```

Then open: http://127.0.0.1:5000

## Project Files Overview

- **app.py** - Main Flask application (Use this for local development)
- **colab_localhost_dashboard.py** - Colab version with ngrok (Don't use in VS Code)
- **deep_ensembles_risk_aware.py** - Standalone training script
- **templates/index.html** - Dashboard UI

## Common Tasks

### Update Dependencies
```bash
pip install -r requirements.txt --upgrade
```

### Clean Python Cache
Run task: "Clean Python Cache" (Ctrl + Shift + P → Run Task)

### View Logs
All console output appears in the integrated terminal

## Troubleshooting

**Virtual environment not activating?**
- Close and reopen VS Code
- Check that Python extension is installed

**Port 5000 already in use?**
- Edit `app.py` and change port number
- Or kill the process using port 5000

**Import errors?**
- Make sure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

## Next Steps

1. ✅ Setup complete
2. ✅ Install dependencies  
3. ▶️ Run the app (F5)
4. 🌐 Open browser to http://127.0.0.1:5000
5. 🧠 Click "Train Model" in the dashboard
