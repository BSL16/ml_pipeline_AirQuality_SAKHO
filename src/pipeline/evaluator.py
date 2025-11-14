"""
Model evaluation module for Air Quality ML Pipeline.

This module provides core evaluation functionality used by the package.
For detailed evaluation with visualizations, see utils.evaluation_utils.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold,KFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# TODO Import GridSearchCV for hyperparameter optimization (Workshop 3)
from sklearn.model_selection import GridSearchCV

# TODO Import MLflow (Workshop 4)
import mlflow
from utils.config import N_SPLITS, RANDOM_STATE
from utils.logger import get_logger, LogLevel


class Evaluator:
    """
    Core evaluator for air quality prediction models.
    
    This class handles basic model evaluation including cross-validation
    and metrics calculation used by the package components.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            
        Returns:
            Dictionary with calculated metrics
        """
        # TODO Calculate comprehensive regression metrics
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Create metrics dictionary
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        return metrics
    
    def cross_validate_model(self, model, X, y, groups=None):
        """
        Perform cross-validation using GroupKFold.
        
        This method uses GroupKFold to ensure entire cities are either in training 
        OR validation, never both, preventing data leakage.
        
        Args:
            model: Scikit-learn model to evaluate
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Dictionary with cross-validation results
        """
        logger = get_logger()
        logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # TODO Set up GroupKFold cross-validation
        
        # If groups provided, use GroupKFold with N_SPLITS and RANDOM_STATE
        with mlflow.start_run(run_name="cross_validation"):
            if groups is not None:
                splitter = GroupKFold(n_splits=N_SPLITS)
                splits = splitter.split(X, y, groups)
                
            # Else if no groups provided, use KFold with N_SPLITS, shuffle=True and RANDOM_STATE
            else:
                splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
                splits = splitter.split(X, y)
                
                
            fold_results = []
            # TODO Perform cross-validation enumerating folds
            for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
                # Split data
                X_train = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
                X_val   = X.iloc[val_idx] if hasattr(X, "iloc") else X[val_idx]
                y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
                y_val   = y.iloc[val_idx] if hasattr(y, "iloc") else y[val_idx]        
                # Train model
                model.fit(X_train, y_train)
                # Predict
                y_pred = model.predict(X_val)

                
                # Calculate metrics and append to fold_results
                rmse = root_mean_squared_error(y_true=y_val,y_pred= y_pred)
                mae = mean_absolute_error(y_val,y_pred)
                r2= r2_score(y_val, y_pred)
                
                fold_results.append({
                "rmse": float(rmse),
                "mae": float(mae),
                "r2": float(r2)
                })
                # Logging
                logger.substep(f"Fold {fold_idx}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
            
            # Aggregate results
            cv_results = {}
            # Enumerate metrics and calculate mean/std across folds
            for metric in fold_results[0].keys():
                values = [fold[metric] for fold in fold_results]
                cv_results[f'{metric}_mean'] = np.mean(values)
                cv_results[f'{metric}_std'] = np.std(values)
            
            # TODO Add MLflow cross-validation metrics logging (Workshop 4) 
            try:      
                # Log cross-validation results (metrics only - must be numeric)
                for key, value in cv_results.items():
                    mlflow.log_metric(key, value)
                # Add additional CV metadata (metrics only - must be numeric)
                mlflow.log_metric("n_splits", N_SPLITS)

                # Log strategy as parameter (strings allowed in parameters)
                strategy = "GroupKFold" if groups is not None else "KFold"
                mlflow.log_param("cv_strategy", strategy)
            except Exception:
                logger.info("MLflow not available or failed to log. Skipping MLflow logging.", LogLevel.VERBOSE)
                
            # Logging
            if logger.level >= LogLevel.NORMAL:
                print(f"  Average: RMSE={cv_results['rmse_mean']:.3f}±{cv_results['rmse_std']:.3f}")
            
            return cv_results
    
    
    def hyperparameter_optimization_cv(self, model, param_grid, X, y, groups=None):
        """
        Perform hyperparameter optimization using GridSearchCV with geographic cross-validation.
        
        This method combines GridSearchCV with GroupKFold to ensure that entire cities
        are either in training OR validation during hyperparameter search, preventing data leakage.
        
        Args:
            model: Scikit-learn model to optimize
            param_grid: Dictionary of hyperparameters to search
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # TODO Add hyperparameter optimization with geographic cross-validation (Workshop 3)
        # Set up cross-validation strategy
        if groups is not None:
            cv_strategy = GroupKFold(n_splits=N_SPLITS)
        else:
            cv_strategy = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        # Configure GridSearchCV with geographic cross-validation
        grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
        )
        
        # Fit GridSearchCV
        if groups is not None:
            grid_search.fit(X, y, groups=groups)
        else:
            grid_search.fit(X, y)
        # Extract results (GridSearchCV returns negative RMSE, convert to positive)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = -grid_search.best_score_ 
        # Logging
        logger.success(f"Best RMSE: {best_score:.3f}")
        if logger.level >= LogLevel.NORMAL:
            print(f"  Best parameters: {best_params}")
        
        return best_model, best_params, best_score

