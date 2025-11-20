"""
Model training module for Air Quality ML Pipeline.

This module handles model training, comparison and evaluation.
Students need to complete the TODO sections.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# TODO Import additional models (Workshop 3)
import xgboost as xgb
import lightgbm as lgb

# TODO Import MLflow (Workshop 4)
import mlflow

from utils.config import MODEL_TYPES, RANDOM_STATE, TARGET_COL, CITY_COL
from .evaluator import Evaluator
from utils.logger import get_logger



class ModelTrainer:
    """
    Model trainer for air quality prediction.
    
    Handles training of different regression models, model comparison,
    and model persistence.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.trained_models = {}
        self.evaluator = Evaluator()
        self.best_model = None
        self.best_model_name = None
    
    def create_model(self, model_type, **params):
        """
    Create a model instance of the specified type.
    
    Factory method that instantiates different types of regression models
    with appropriate default configurations and custom parameters.
    
    Parameters
    ----------
    model_type : str
        Type of model ('linear', 'xgboost', 'lightgbm')
    **params : dict
        Model-specific parameters to override defaults
        
    Returns
    -------
    sklearn-compatible estimator
        Initialized model instance ready for training
        
    Raises
    ------
    ValueError
        If model_type is not supported
    ImportError
        If required libraries are not installed
    """
    
        model_type = model_type.lower()
            
        if model_type == 'linear':
            try:
                model = LinearRegression(**params)
            except ImportError:
                raise ImportError("Scikit-learn is not installed. Please install it to use this model type.")
            
        elif model_type == 'xgboost':
            try:
                # Default XGBoost params for regression with reproducibility.
                xgb_params = {"objective": "reg:squarederror", "random_state": RANDOM_STATE}
                # Allow passed params to override defaults
                xgb_params.update(params)
                model = xgb.XGBRegressor(**xgb_params)
            except ImportError:
                raise ImportError("XGBoost is not installed. Please install it to use this model type.")

        elif model_type == 'lightgbm':
            try:
                # Default LightGBM params for regression and quieter output.
                lgb_params = {"objective": "regression", "verbose": -1, "random_state": RANDOM_STATE}
                # Allow passed params to override defaults
                lgb_params.update(params)
                model = lgb.LGBMRegressor(**lgb_params)
            except ImportError:
                raise ImportError("LightGBM is not installed. Please install it to use this model type.")
            
        else :
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")   

        return model

    def train_single_model(self, X, y, model_type='linear', **model_params):
        logger = get_logger()
        logger.substep(f"Training {model_type.title()} Model")

        # Create model instance
        model = self.create_model(model_type, **model_params)

        # Log parameters if MLflow run is active (Workshop 4)
        if mlflow.active_run():
            mlflow.log_params({
                'model_type': model_type,
                'n_features': X.shape[1],
                'n_samples': X.shape[0],
                **model_params
            })

        # Train the model
        model.fit(X, y)

        # Store trained model
        self.trained_models[model_type] = model

        # Calculate training score
        train_score = model.score(X, y)

        # Log training score if MLflow run is active (Workshop 4)
        if mlflow.active_run():
            mlflow.log_metric("train_r2", train_score)

        with logger.indent():
            logger.model_info(f"Training R² score: {train_score:.4f}")

        logger.success(f"{model_type.title()} model training completed")

        return model

    
    
    def predict(self, model, X):
        """
        Make predictions using a trained model.
        
        Args:
            model: Trained model
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        logger = get_logger()
        
        # TODO Make predictions using model
        predictions = model.predict(X)
        # Logging
        logger.success(f"Generated {len(predictions)} predictions")
        
        return predictions
