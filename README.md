# Random Forest Order Prediction System

A machine learning project that predicts customer food orders based on their zone using Random Forest classification.

## Features

- Predicts customer food orders based on:
  - Geographic zone (North, South, East, West, Central)
  - Time of day (Morning, Afternoon, Evening, Night)
  - Weather conditions (Sunny, Rainy, Cloudy, Windy)
  - Day type (Weekday, Weekend)
  - Customer age
  - Previous order history

- Each zone has distinct food preferences
- Model provides prediction probabilities for better decision-making
- Interactive demo for testing custom scenarios

## Installation

### Prerequisites
- Python 3.7+
- pip3

### Install Dependencies
```bash
pip3 install -r requirements.txt
```

## Quick Start

Run everything at once:
```bash
./run.sh
```

Or run step by step:

1. Generate training data:
```bash
python3 generate_data.py
```

2. Train the Random Forest model:
```bash
python3 predict_orders.py
```

3. Run interactive demo:
```bash
python3 demo_prediction.py
```

## Files Description

- `generate_data.py` - Creates synthetic training data with zone-based preferences
- `predict_orders.py` - Trains the Random Forest model and evaluates performance
- `demo_prediction.py` - Interactive demo for making predictions
- `requirements.txt` - Python package dependencies
- `run.sh` - Bash script to run the entire pipeline
- `customer_orders.csv` - Generated training data
- `order_predictor_model.pkl` - Saved trained model

## Model Performance

The model achieves ~26% accuracy across 8 food categories, which is better than random guessing (12.5%). Key insights:
- Customer age is the most important feature
- Zone location is the second most important feature
- The model successfully learns zone-specific preferences

## Zone Preferences

- **North**: Pizza, Burger-heavy preferences
- **South**: Tacos, Chicken preferences
- **East**: Sushi, Salad preferences
- **West**: Burger, Pizza preferences
- **Central**: Pasta, balanced preferences

## Interactive Usage

After training, run:
```bash
python3 demo_prediction.py
```