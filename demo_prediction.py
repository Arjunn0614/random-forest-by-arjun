import pandas as pd
import joblib

def load_trained_model():
    saved_data = joblib.load('order_predictor_model.pkl')
    return saved_data

def predict_single_order(model_data, zone, time_of_day, weather, day_type, customer_age, previous_orders):
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    feature_columns = model_data['feature_columns']
    
    input_data = pd.DataFrame({
        'zone': [zone],
        'time_of_day': [time_of_day],
        'weather': [weather],
        'day_type': [day_type],
        'customer_age': [customer_age],
        'previous_orders': [previous_orders]
    })
    
    for col in ['zone', 'time_of_day', 'weather', 'day_type']:
        input_data[col] = label_encoders[col].transform(input_data[col])
    
    prediction_encoded = model.predict(input_data[feature_columns])
    prediction = label_encoders['target'].inverse_transform(prediction_encoded)[0]
    
    proba = model.predict_proba(input_data[feature_columns])[0]
    classes = label_encoders['target'].classes_
    probabilities = dict(zip(classes, proba))
    
    return prediction, probabilities

def main():
    print("Loading trained model...")
    model_data = load_trained_model()
    print("Model loaded successfully!\n")
    
    test_cases = [
        {'zone': 'North', 'time_of_day': 'Evening', 'weather': 'Rainy', 'day_type': 'Weekend', 'customer_age': 25, 'previous_orders': 5},
        {'zone': 'South', 'time_of_day': 'Afternoon', 'weather': 'Sunny', 'day_type': 'Weekday', 'customer_age': 35, 'previous_orders': 3},
        {'zone': 'East', 'time_of_day': 'Morning', 'weather': 'Cloudy', 'day_type': 'Weekend', 'customer_age': 45, 'previous_orders': 8},
        {'zone': 'West', 'time_of_day': 'Night', 'weather': 'Windy', 'day_type': 'Weekday', 'customer_age': 22, 'previous_orders': 2},
        {'zone': 'Central', 'time_of_day': 'Evening', 'weather': 'Sunny', 'day_type': 'Weekend', 'customer_age': 30, 'previous_orders': 6}
    ]
    
    print("="*60)
    print("DEMO PREDICTIONS")
    print("="*60)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print(f"  Zone: {test['zone']}")
        print(f"  Time: {test['time_of_day']}")
        print(f"  Weather: {test['weather']}")
        print(f"  Day Type: {test['day_type']}")
        print(f"  Customer Age: {test['customer_age']}")
        print(f"  Previous Orders: {test['previous_orders']}")
        
        prediction, probabilities = predict_single_order(
            model_data,
            test['zone'],
            test['time_of_day'],
            test['weather'],
            test['day_type'],
            test['customer_age'],
            test['previous_orders']
        )
        
        print(f"\n  Predicted Order: {prediction}")
        print(f"\n  Top 3 Probabilities:")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
        for item, prob in sorted_probs:
            print(f"    - {item}: {prob*100:.1f}%")
        print("-"*60)
    
    import sys
    if sys.stdin.isatty():
        print("\n" + "="*60)
        print("INTERACTIVE PREDICTION")
        print("="*60)
        print("\nYou can now make custom predictions!")
        print("Available options:")
        print("  Zones: North, South, East, West, Central")
        print("  Time: Morning, Afternoon, Evening, Night")
        print("  Weather: Sunny, Rainy, Cloudy, Windy")
        print("  Day Type: Weekday, Weekend")
        
        while True:
            print("\nEnter 'quit' to exit or press Enter to make a prediction")
            user_input = input("> ")
            if user_input.lower() == 'quit':
                break
            
            try:
                zone = input("Zone: ")
                time = input("Time of day: ")
                weather = input("Weather: ")
                day = input("Day type: ")
                age = int(input("Customer age: "))
                orders = int(input("Previous orders: "))
                
                prediction, probabilities = predict_single_order(
                    model_data, zone, time, weather, day, age, orders
                )
                
                print(f"\n Predicted Order: {prediction}")
                print("\nTop 3 Probabilities:")
                sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
                for item, prob in sorted_probs:
                    print(f"  - {item}: {prob*100:.1f}%")
            
            except Exception as e:
                print(f"Error: {e}")
                print("Please check your input values and try again.")
    else:
        print("Run 'python3 demo_prediction.py' directly for interactive predictions.")

if __name__ == "__main__":
    main()