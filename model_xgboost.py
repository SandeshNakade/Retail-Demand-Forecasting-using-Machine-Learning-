"""
=============================================================
XGBoost Model for Retail Demand Forecasting
=============================================================
An advanced gradient boosting algorithm that builds ensemble
models sequentially, each correcting errors of previous ones.

Strengths:
  - State-of-the-art performance
  - Efficient and scalable
  - Handles sparse data well
  - Built-in regularization
  - Excellent feature importance scores
  - Fast training and inference

Weaknesses:
  - More complex hyperparameter tuning
  - Can be prone to overfitting if not properly tuned
  - Less interpretable than simpler models
  - Requires careful handling of categorical features
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


class XGBoostModel:
    """XGBoost pipeline for demand forecasting."""
    
    def __init__(self, n_estimators=100, learning_rate=0.1, 
                 max_depth=6, subsample=0.8, colsample_bytree=0.8,
                 random_state=42, n_jobs=-1, verbose=0):
        """
        Initialize the XGBoost model.
        
        Parameters:
        -----------
        n_estimators : int, default=100
            Number of boosting rounds
        learning_rate : float, default=0.1
            Step size shrinkage (eta)
        max_depth : int, default=6
            Maximum depth of trees
        subsample : float, default=0.8
            Fraction of samples used for fitting trees
        colsample_bytree : float, default=0.8
            Fraction of features used for fitting trees
        random_state : int, default=42
            Random state for reproducibility
        n_jobs : int, default=-1
            Number of parallel threads
        verbose : int, default=0
            Verbosity level
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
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
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=self.verbose
        )
        self.pipeline = Pipeline(
            steps=[
                ('preprocessor', self.preprocessor),
                ('model', self.model)
            ]
        )
        return self.pipeline
    
    def train(self, X_train, y_train):
        """
        Train the XGBoost model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series or np.ndarray
            Training target values
        """
        print(f"Training XGBoost model with {self.n_estimators} estimators...")
        self.pipeline.fit(X_train, y_train)
        print("[SUCCESS] XGBoost model trained")
    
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
        
        print(f"XGBoost Evaluation:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        return self.results
    
    def get_feature_importance(self, feature_names, importance_type='weight'):
        """
        Get feature importances from the trained XGBoost model.
        
        Parameters:
        -----------
        feature_names : list
            Names of features for interpretation
        importance_type : str, default='weight'
            Type of importance: 'weight', 'gain', 'cover', 'total_gain', 'total_cover'
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with feature names and importance scores, sorted by importance
        """
        if self.model is None:
            return None
        
        importances = self.model.get_booster().get_score(importance_type=importance_type)
        
        feature_importance_df = pd.DataFrame(
            list(importances.items()),
            columns=['Feature', 'Importance']
        ).sort_values('Importance', ascending=False)
        
        return feature_importance_df
    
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
    model = XGBoostModel(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6
    )
    model.build_preprocessor(categorical_cols, numerical_cols)
    model.build_pipeline()
    model.train(X_train, y_train)
    
    # Evaluate
    model.evaluate(X_test, y_test)
    
    # Save
    model.save('models/xgboost_pipeline.pkl')


if __name__ == "__main__":
    main()
