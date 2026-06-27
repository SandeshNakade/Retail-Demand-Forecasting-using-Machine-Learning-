import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def main():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_csv('retail_complex_10000.csv')
    
    # 2. Separate Features and Target
    X = df.drop('Quantity', axis=1)
    y = df['Quantity']
    
    # 3. Preprocessing Setup
    # Categorical and numerical columns based on our dataset
    categorical_cols = ['Category', 'Sub-Category', 'Region', 'Segment']
    numerical_cols = ['Month', 'Year', 'Discount', 'Price', 'Lag_1', 'Rolling_Mean']
    
    # Column transformer to apply scaling to numerical and encoding to categorical
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ])
    
    # 4. Split Data (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Define Models to train
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    # Create directory to save models
    os.makedirs('models', exist_ok=True)
    
    # 6. Train and Evaluate each model sequentially
    print("\nStarting model training phase...\n" + "-"*30)
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Create pipeline for clean processing
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('model', model)])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict on test set
        y_pred = pipeline.predict(X_test)
        
        # Evaluate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Store results
        results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}
        print(f"[SUCCESS] {name} Completed -> R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}\n")
        
        # Save pipeline (includes preprocessor + trained model)
        filename = f'models/{name.replace(" ", "_").lower()}_pipeline.pkl'
        joblib.dump(pipeline, filename)
        
    # Save the evaluation results dictionary for the Streamlit dashboard
    joblib.dump(results, 'models/model_results.pkl')
    print("-"*30)
    print("[SUCCESS] All models trained and saved successfully in the 'models' directory.")

if __name__ == "__main__":
    main()
