@echo off

echo Installing dependencies...
python -m pip install -r requirements.txt

echo.
echo Starting Signal Similarity Visualizer...
python src/main.py

pause
