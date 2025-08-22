import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

class OrderPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.label_encoders = {}
        self.feature_columns = ['zone', 'time_of_day', 'weather', 'day_type', 'customer_age', 'previous_orders']
        
    def preprocess_data(self, df, fit=True):
        X = df[self.feature_columns].copy()
        
        categorical_columns = ['zone', 'time_of_day', 'weather', 'day_type']
        
        for col in categorical_columns:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col])
            else:
                X[col] = self.label_encoders[col].transform(X[col])
        
        return X
    
    def train(self, X_train, y_train):
        self.label_encoders['target'] = LabelEncoder()
        y_train_encoded = self.label_encoders['target'].fit_transform(y_train)
        
        self.model.fit(X_train, y_train_encoded)
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def predict(self, X_test):
        predictions_encoded = self.model.predict(X_test)
        predictions = self.label_encoders['target'].inverse_transform(predictions_encoded)
        return predictions
    
    def predict_proba(self, X_test):
        proba = self.model.predict_proba(X_test)
        classes = self.label_encoders['target'].classes_
        return pd.DataFrame(proba, columns=classes)
    
    def save_model(self, filename='order_predictor_model.pkl'):
        joblib.dump({
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }, filename)
        print(f"Model saved to {filename}")
    
    def load_model(self, filename='order_predictor_model.pkl'):
        saved_data = joblib.load(filename)
        self.model = saved_data['model']
        self.label_encoders = saved_data['label_encoders']
        self.feature_columns = saved_data['feature_columns']
        print(f"Model loaded from {filename}")

def main():
    print("Loading data...")
    df = pd.read_csv('customer_orders.csv')
    print(f"Loaded {len(df)} records\n")
    
    predictor = OrderPredictor()
    
    X = predictor.preprocess_data(df, fit=True)
    y = df['ordered_item']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Random Forest model...")
    feature_importance = predictor.train(X_train, y_train)
    print("\nFeature Importance:")
    print(feature_importance)
    
    print("\n" + "="*50)
    print("Model Evaluation")
    print("="*50)
    
    y_pred = predictor.predict(X_test)
    
    y_test_encoded = predictor.label_encoders['target'].transform(y_test)
    y_pred_encoded = predictor.label_encoders['target'].transform(y_pred)
    
    accuracy = accuracy_score(y_test_encoded, y_pred_encoded)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    predictor.save_model()
    
    print("\n" + "="*50)
    print("Zone-wise Prediction Analysis")
    print("="*50)
    
    for zone in df['zone'].unique():
        zone_data = df[df['zone'] == zone]
        most_common = zone_data['ordered_item'].value_counts().head(3)
        print(f"\n{zone} Zone:")
        print("  Most common orders (actual):")
        for item, count in most_common.items():
            print(f"    - {item}: {count/len(zone_data)*100:.1f}%")
        
        test_zone_mask = X_test['zone'] == predictor.label_encoders['zone'].transform([zone])[0]
        zone_predictions = pd.Series(y_pred)[test_zone_mask.values]
        if len(zone_predictions) > 0:
            pred_counts = zone_predictions.value_counts().head(3)
            print("  Most common predictions:")
            for item, count in pred_counts.items():
                print(f"    - {item}: {count/len(zone_predictions)*100:.1f}%")
    
    return predictor

if __name__ == "__main__":
    predictor = main()