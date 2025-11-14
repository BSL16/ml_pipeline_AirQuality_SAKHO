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
        """
        model_type = model_type.lower()

        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")

        if model_type == 'linear':
            model = LinearRegression(**params)

        elif model_type == 'xgboost':
            model = xgb.XGBRegressor(random_state=RANDOM_STATE, **params)

        elif model_type == 'lightgbm':
            model = lgb.LGBMRegressor(random_state=RANDOM_STATE, **params)

        return model

    def train_single_model(self, X, y, model_type='linear', **model_params):
        logger = get_logger()
        logger.substep(f"Training {model_type.title()} Model")

        # Chaque modèle = un run différent
        with mlflow.start_run(run_name=f"{model_type}_model"):
            
            # Create model instance
            model = self.create_model(model_type, **model_params)

            # Log parameters
            mlflow.log_params(model_params)
            mlflow.log_param("model_type", model_type)

            # Train the model
            model.fit(X, y)

            # Store trained model
            self.trained_models[model_type] = model

            # Score
            train_score = model.score(X, y)
            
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
