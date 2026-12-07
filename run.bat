@echo off
rem Double-click to start the GUI. First run creates .venv and installs dependencies.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -m venv .venv
.venv\Scripts\python -m pip install -q -r requirements.txt || (echo Install failed & pause & exit /b 1)
if not exist models\multilingual-e5-small\model.safetensors .venv\Scripts\python src\fetch_model.py
.venv\Scripts\python -m streamlit run src\app.py
pause
