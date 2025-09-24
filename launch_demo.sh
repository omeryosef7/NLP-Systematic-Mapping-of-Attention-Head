#!/bin/bash
# Enhanced Attention Head Demo Launcher
# Navigate to demo directory and run Streamlit

echo "🚀 Launching Enhanced Attention Head Analysis Demo..."
echo "📁 Entering attention_demo directory..."

cd attention_demo

echo "🔍 Checking dependencies..."
python -c "import streamlit, plotly, pandas, numpy; print('✅ All dependencies available')" || {
    echo "❌ Missing dependencies. Installing..."
    pip install -r requirements.txt
}

echo "🎯 Starting Streamlit demo..."
echo "🌐 The demo will open in your browser automatically"
echo "📊 Features: Rich dataset concepts, sample data, confidence scoring"
echo ""

streamlit run main.py