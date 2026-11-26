@echo off
title Used Car Advisor
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo Checking packages (first run may take a minute)...
python -m pip install -q streamlit altair lightgbm scikit-learn pandas
echo Starting the app - it will open in your browser. Keep this window open; close it to stop the app.
python -m streamlit run app.py
pause
