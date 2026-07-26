#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "Installing Python dependencies..."
pip install -r requirements.txt

echo "Running training pipeline..."
python run.py

echo "Starting Streamlit dashboard..."
streamlit run dashboard/app.py
