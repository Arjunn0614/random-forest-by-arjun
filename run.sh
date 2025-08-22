#!/bin/bash

echo "🚀 Random Forest Order Prediction System"
echo "========================================"
echo ""

echo "📦 Installing dependencies..."
pip3 install -r requirements.txt

echo ""
echo "📊 Generating training data..."
python3 generate_data.py

echo ""
echo "🤖 Training Random Forest model..."
python3 predict_orders.py

echo ""
echo "🎮 Running demo predictions..."
python3 demo_prediction.py