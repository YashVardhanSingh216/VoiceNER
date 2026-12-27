@echo off
cd /d "%~dp0"

start "Voice NER Backend" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app"

timeout /t 3 /nobreak >nul

start "Voice NER Frontend" cmd /k ".venv\Scripts\python.exe -m streamlit run app/app.py"

exit