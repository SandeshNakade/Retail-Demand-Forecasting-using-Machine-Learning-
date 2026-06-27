"""
=============================================================
Decision Tree Model for Retail Demand Forecasting
=============================================================
A tree-based model that partitions the feature space
into hierarchical decision regions.

Strengths:
  - Captures non-linear relationships
  - Handles both numerical and categorical features well
  - Provides feature importance insights
  - Easy to understand and visualize

Weaknesses:
  - Prone to overfitting
  - Can create unnecessarily complex trees
  - Unstable with small data changes
  - Single tree may underperform ensemble methods
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


class DecisionTreeModel:
    """Decision Tree pipeline for demand forecasting."""
    
    def __init__(self, max_depth=None, min_samples_split=2, 
                 min_samples_leaf=1, random_state=42):
        """
        Initialize the Decision Tree model.
        
        Parameters:
        -----------
        max_depth : int or None, default=None
            Maximum depth of the tree
        min_samples_split : int, default=2
            Minimum samples required to split a node
        min_samples_leaf : int, default=1
            Minimum samples required at a leaf node
        random_state : int, default=42
            Random state for reproducibility
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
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
        self.model = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state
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
        Train the Decision Tree model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series or np.ndarray
            Training target values
        """
        print("Training Decision Tree model...")
        self.pipeline.fit(X_train, y_train)
        print("[SUCCESS] Decision Tree model trained")
    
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
        
        print(f"Decision Tree Evaluation:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        return self.results
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importances from the trained tree.
        
        Parameters:
        -----------
        feature_names : list
            Names of features for interpretation
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with feature names and importance scores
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
    model = DecisionTreeModel(max_depth=20)
    model.build_preprocessor(categorical_cols, numerical_cols)
    model.build_pipeline()
    model.train(X_train, y_train)
    
    # Evaluate
    model.evaluate(X_test, y_test)
    
    # Save
    model.save('models/decision_tree_pipeline.pkl')


if __name__ == "__main__":
    main()
