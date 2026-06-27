"""
=============================================================
Linear Regression Model for Retail Demand Forecasting
=============================================================
A simple yet effective baseline model that assumes a linear
relationship between features and demand quantity.

Strengths:
  - Interpretable coefficients
  - Fast training and prediction
  - Good baseline for performance comparison
  - Works well with scaled numerical features

Weaknesses:
  - Cannot capture non-linear patterns
  - Sensitive to outliers
  - Assumes linear relationships
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


class LinearRegressionModel:
    """Linear Regression pipeline for demand forecasting."""
    
    def __init__(self, random_state=42):
        """
        Initialize the Linear Regression model.
        
        Parameters:
        -----------
        random_state : int, default=42
            Random state for reproducibility
        """
        self.random_state = random_state
        self.pipeline = None
        self.preprocessor = None
        self.model = None
        self.results = {}
        
    def build_preprocessor(self, categorical_cols, numerical_cols):
        """
        Build the preprocessing pipeline.
        
        Parameters:
        -----------
        categorical_cols : list
            List of categorical column names
        numerical_cols : list
            List of numerical column names
        
        Returns:
        --------
        ColumnTransformer
            The preprocessing pipeline
        """
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
            ]
        )
        return self.preprocessor
    
    def build_pipeline(self):
        """
        Build the complete pipeline with preprocessor and model.
        
        Returns:
        --------
        Pipeline
            The complete preprocessing + model pipeline
        """
        self.model = LinearRegression()
        self.pipeline = Pipeline(
            steps=[
                ('preprocessor', self.preprocessor),
                ('model', self.model)
            ]
        )
        return self.pipeline
    
    def train(self, X_train, y_train):
        """
        Train the Linear Regression model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series or np.ndarray
            Training target values
        """
        print("Training Linear Regression model...")
        self.pipeline.fit(X_train, y_train)
        print("[SUCCESS] Linear Regression model trained")
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features for prediction
        
        Returns:
        --------
        np.ndarray
            Predicted values
        """
        return self.pipeline.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance on test set.
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series or np.ndarray
            Test target values
        
        Returns:
        --------
        dict
            Dictionary containing R2, MAE, and RMSE scores
        """
        y_pred = self.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        self.results = {
            'R2': r2,
            'MAE': mae,
            'RMSE': rmse
        }
        
        print(f"Linear Regression Evaluation:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        return self.results
    
    def save(self, filepath):
        """
        Save the trained model pipeline to disk.
        
        Parameters:
        -----------
        filepath : str
            Path where the model should be saved
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.pipeline, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """
        Load a trained model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
        """
        self.pipeline = joblib.load(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Main execution function for standalone training."""
    # Load data
    print("Loading data...")
    df = pd.read_csv('retail_complex_10000.csv')
    
    # Separate features and target
    X = df.drop('Quantity', axis=1)
    y = df['Quantity']
    
    # Define columns
    categorical_cols = ['Category', 'Sub-Category', 'Region', 'Segment']
    numerical_cols = ['Month', 'Year', 'Discount', 'Price', 'Lag_1', 'Rolling_Mean']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Initialize and train model
    model = LinearRegressionModel()
    model.build_preprocessor(categorical_cols, numerical_cols)
    model.build_pipeline()
    model.train(X_train, y_train)
    
    # Evaluate
    model.evaluate(X_test, y_test)
    
    # Save
    model.save('models/linear_regression_pipeline.pkl')


if __name__ == "__main__":
    main()
