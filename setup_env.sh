#!/bin/bash

# Setup script for DeepSeek-OCR with compatible Python version

echo "Creating conda environment with Python 3.12..."
conda create -n deepseek-ocr python=3.12 -y

echo "Activating environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepseek-ocr

echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Setup complete! To use this environment, run:"
echo "  conda activate deepseek-ocr"
