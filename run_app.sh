#!/bin/bash

# Disable Streamlit file watching to avoid torch.classes errors
export STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
export STREAMLIT_SERVER_HEADLESS=true
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

echo "🚀 Starting DeepSeek OCR App..."
echo "📍 App will open at: http://localhost:8501"
echo "💡 Using cached model - should load quickly!"

streamlit run streamlit_ocr.py