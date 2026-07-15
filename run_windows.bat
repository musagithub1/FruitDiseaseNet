@echo off
setlocal
cd /d "%~dp0"
python -m streamlit run streamlit_app.py
if errorlevel 1 (
  echo.
  echo FruitDiseaseNet did not start. Run check_setup.py for diagnostics.
  pause
)
