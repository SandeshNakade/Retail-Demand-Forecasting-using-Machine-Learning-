"""
=============================================================
Random Forest Model for Retail Demand Forecasting
=============================================================
An ensemble method that combines multiple decision trees
through bagging to improve predictions and reduce overfitting.

Strengths:
  - Excellent generalization performance
  - Reduces overfitting compared to single trees
  - Provides robust feature importance
  - Handles non-linear patterns well
  - Works well with mixed feature types

Weaknesses:
  - Less interpretable than single decision trees
  - Computationally more expensive
  - Requires tuning of hyperparameters
  - May not be suitable for very large datasets
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


class RandomForestModel:
    """Random Forest pipeline for demand forecasting."""
    
    def __init__(self, n_estimators=100, max_depth=None, 
                 min_samples_split=2, min_samples_leaf=1, 
                 random_state=42, n_jobs=-1):
        """
        Initialize the Random Forest model.
        
        Parameters:
        -----------
        n_estimators : int, default=100
            Number of trees in the forest
        max_depth : int or None, default=None
            Maximum depth of trees
        min_samples_split : int, default=2
            Minimum samples required to split a node
        min_samples_leaf : int, default=1
            Minimum samples required at a leaf node
        random_state : int, default=42
            Random state for reproducibility
        n_jobs : int, default=-1
            Number of jobs to run in parallel (-1 means use all processors)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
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
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs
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
        Train the Random Forest model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series or np.ndarray
            Training target values
        """
        print(f"Training Random Forest model with {self.n_estimators} trees...")
        self.pipeline.fit(X_train, y_train)
        print("[SUCCESS] Random Forest model trained")
    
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
    
    def predict_with_uncertainty(self, X):
        """
        Make predictions with prediction intervals using the forest.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features for prediction
        
        Returns:
        --------
        tuple
            (predictions, std_predictions) - point estimates and standard deviations
        """
        predictions = []
        for estimator in self.model.estimators_:
            predictions.append(estimator.predict(self.pipeline.named_steps['preprocessor'].transform(X)))
        
        predictions = np.array(predictions)
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)
        
        return mean_pred, std_pred
    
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
        
        print(f"Random Forest Evaluation:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        return self.results
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importances from the trained forest.
        
        Parameters:
        -----------
        feature_names : list
            Names of features for interpretation
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with feature names and importance scores, sorted by importance
        """
        if self.model is None:
            return None
        
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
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
    model = RandomForestModel(n_estimators=100)
    model.build_preprocessor(categorical_cols, numerical_cols)
    model.build_pipeline()
    model.train(X_train, y_train)
    
    # Evaluate
    model.evaluate(X_test, y_test)
    
    # Save
    model.save('models/random_forest_pipeline.pkl')


if __name__ == "__main__":
    main()
