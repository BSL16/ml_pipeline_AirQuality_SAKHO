#!/usr/bin/env python3
"""
Simple Air Quality ML Pipeline with Inline MLflow Integration

This pipeline includes MLflow logging directly in the main workflow without
utility functions, making it easy for students to understand.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import os
import traceback

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline.data_processor import DataProcessor
from pipeline.feature_engineer import FeatureEngineer
from pipeline.model_trainer import ModelTrainer
from pipeline.evaluator import Evaluator
from utils.config import MODEL_TYPES, TARGET_COL, CITY_COL, DEFAULT_PARAM_GRIDS, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME

from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed

# Import parameter grids for optimization (Workshop 3)
from sklearn.model_selection import GridSearchCV

# TODO Import MLflow (Workshop 4)
import mlflow


def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()
    mlflow_run = None  # Initialize mlflow_run for finally block
    
    # try block to catch exceptions in the all pipeline
    try:

        # MLflow setup and run start (Workshop 4)
        if args.mlflow:
            # Configuration MLflow
            mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

            # Create descriptive run name
            run_name = f"{args.model}_{args.method}_{args.n_features}features"
            if args.optimize:
                run_name += "_optimized"

        # Start MLflow run if enabled (will wrap entire pipeline)
        if args.mlflow:
            mlflow_run = mlflow.start_run(run_name=run_name)
            mlflow_run.__enter__()

            # Set tags for MLflow UI organization
            mlflow.set_tag("dataset", "Air Quality Dataset")
            mlflow.set_tag("model.name", args.model)  # Special tag for Model column
            mlflow.set_tag("pipeline.version", "1.0")

            # Log initial pipeline parameters
            mlflow.log_params({
                "model_type": args.model,
                "feature_selection_method": args.method,
                "n_features_requested": args.n_features,
                "optimization_enabled": args.optimize
            })
    
     
        # Pipeline header with configuration
        logger.header("AIR QUALITY ML PIPELINE")
        with logger.indent():
            logger.info(f"Model: {args.model}")
            logger.info(f"Features: {args.n_features}")
            logger.info(f"Selection method: {args.method}")
            logger.info(f"Optimization: {'Enabled' if args.optimize else 'Disabled'}")
            logger.info(f"MLflow tracking: {'Enabled' if args.mlflow else 'Disabled'}")
            if args.mlflow:
                logger.info("Final model will be retrained on all data and registered in MLflow")

        # Initialize components
        processor = DataProcessor()
        engineer = FeatureEngineer()
        trainer = ModelTrainer()
        evaluator = Evaluator()

        # Step 1: Data Loading and Preprocessing
        logger.step("Data Loading and Preprocessing", 1)
        with logger.timer("Data loading and preprocessing"):
            train_data, test_data = processor.load_and_preprocess()

        # MLflow dataset logging (Workshop 4)
        if args.mlflow:
            # Log dataset metrics (DataFrames cannot be logged as params)
            mlflow.log_metrics({
                "dataset.train_samples": train_data.shape[0],
                "dataset.test_samples": test_data.shape[0],
                "dataset.train_features": train_data.shape[1],
                "dataset.test_features": test_data.shape[1],
                "dataset.total_samples": train_data.shape[0] + test_data.shape[0]
            })
            
        # Step 2: Feature Engineering
        logger.step("Feature Engineering", 2)
        with logger.timer("Feature engineering"):
            train_features, test_features = engineer.extract_all_features(train_data, test_data)

        with logger.indent():
            logger.data_info(f"Original features: {train_data.shape[1]}")
            logger.feature_info(f"Features after engineering: {train_features.shape[1]}")

        # Step 3: Feature Selection
        logger.step("Feature Selection", 3)
        with logger.timer("Feature selection"):
            selected_features = engineer.select_best_features(
                train_features, 
                method=args.method, 
                n_features=args.n_features
            )

        logger.feature_info(f"Selected {len(selected_features)} features")

        # MLflow feature selection logging (Workshop 4)
        # Note: engineer.select_best_features() already logs MLflow parameters
        # We just log additional pipeline-specific info
        if args.mlflow:
            mlflow.log_metric("features.selected_count", len(selected_features))
            mlflow.log_metric("features.original_count", train_features.shape[1])

        # Step 4: Cross-Validation Evaluation
        logger.step("Cross-Validation Evaluation", 4)
        
        # TODO Create model for cross-validation
        model = trainer.create_model(args.model)

        # TODO Prepare data X, y, and groups for cross-validation
        X = train_features[selected_features]
        y = train_features[TARGET_COL]
        groups = train_features[CITY_COL]

        if not args.optimize:
            with logger.timer("Cross-validation"):
                # Standard cross-validation using Evaluator
                cv_results = evaluator.cross_validate_model(model, X, y, groups)
        else:
            # Hyperparameter optimization logic (Workshop 3)
            # Get parameter grid for the model
            param_grid = DEFAULT_PARAM_GRIDS.get(args.model, None)


            if param_grid is not None:
                # Perform hyperparameter optimization
                logger.info(f"Optimizing hyperparameters for {args.model}...")
                best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                    model, param_grid, X, y, groups
                )

                # MLflow hyperparameter optimization logging (Workshop 4)
                if args.mlflow:
                    # Log best parameters with prefix for clarity
                    best_params_prefixed = {f"best_{k}": v for k, v in best_params.items()}
                    mlflow.log_params(best_params_prefixed)
                    mlflow.log_metric("optimization.best_rmse", best_score)
                    mlflow.log_param("optimization.performed", True)

                # Use optimized model for final evaluation
                model = best_model
                logger.success(f"Best parameters: {best_params}")

                # Quick evaluation to get full cv_results format
                with logger.timer("Cross-validation with optimized model"):
                    cv_results = evaluator.cross_validate_model(model, X, y, groups)
            else:
                # If no grid is defined, use default parameters. C'est bien fait ça avec cv_results = evaluator.cross_validate_model(model, X, y, groups) ?
                logger.info(f"No parameter grid defined for {args.model}, using default parameters")
                with logger.timer("Cross-validation"):
                    cv_results = evaluator.cross_validate_model(model, X, y, groups)

        # Extract results for compatibility
        mean_rmse = cv_results['rmse_mean']
        std_rmse = cv_results['rmse_std']
        mean_r2 = cv_results['r2_mean']
        std_r2 = cv_results['r2_std']
        test_score = None  # Initialize for use outside mlflow block

        # MLflow model and results logging (Workshop 4)
        if args.mlflow:
            # Log cross-validation results as metrics (not params)
            mlflow.log_metrics({
                'cv.rmse_mean': mean_rmse,
                'cv.rmse_std': std_rmse,
                'cv.r2_mean': mean_r2,
                'cv.r2_std': std_r2
            })

            # Prepare and log the trained model
            # Step 1: Prepare clean data for MLflow signature (avoid warnings)
            # Remove rows with missing values and convert to float64
            clean_data = train_features[selected_features + [TARGET_COL]].dropna()
            X_clean = clean_data[selected_features].astype(np.float64)

            # Step 2: Create MLflow model signature
            from mlflow.models import infer_signature
            signature = infer_signature(X_clean, model.predict(X_clean))

            # Step 3: Prepare input example
            input_example = X_clean.head(5)

            # Step 4: Log model to MLflow
            model_name = f"{args.model}_model"
            import importlib
            mlflow_sklearn = importlib.import_module('mlflow.sklearn')
            mlflow_sklearn.log_model(
                sk_model=model,
                name="model",  # Changed from artifact_path to name
                signature=signature,
                input_example=input_example,
                registered_model_name=None  # We'll register later if needed
            )
                

        # Step 5: Save Model (Workshop 4)
        logger.step("Final Model Training and Saving", 5)

        if args.mlflow:
            # Retrain final model on all training data (best practice)
            logger.info("Retraining model on all training data...")

            # Create fresh model instance with best params if optimized
            if args.optimize and param_grid is not None and 'best_params' in locals():
                final_model = trainer.create_model(args.model, **best_params)
            else:
                final_model = trainer.create_model(args.model)

            # Train on all training data
            X_all = train_features[selected_features]
            y_all = train_features[TARGET_COL]
            final_model.fit(X_all, y_all)

            # Calculate training score on training data
            # Note: test_features doesn't have TARGET_COL (it's for predictions only)
            X_train_clean = X_all.dropna()
            y_train_clean = y_all.loc[X_train_clean.index]

            if not X_train_clean.empty:
                train_score = final_model.score(X_train_clean, y_train_clean)
                mlflow.log_metric("final_model.train_r2", train_score)
                logger.success(f"Final model training R² score: {train_score:.4f}")

            # Prepare test features for predictions (no target available)
            X_test_all = test_features[selected_features]

            # Prepare clean data for MLflow model signature
            X_clean_final = X_test_all.dropna().astype(np.float64)

            # Create MLflow signature

            from mlflow.models import infer_signature
            final_signature = infer_signature(X_clean_final, final_model.predict(X_clean_final))

            # Create model name for MLflow
            model_name = f"AirQuality_{args.model}_{args.method}"

            # Log final model to MLflow
            import importlib
            mlflow_sklearn = importlib.import_module('mlflow.sklearn')
            mlflow_sklearn.log_model(
                sk_model=final_model,
                name="final_model",  # Changed from artifact_path to name
                signature=final_signature,
                input_example=X_clean_final.head(5),
                registered_model_name=model_name  # Register model in MLflow Model Registry
            )

            logger.success(f"Final model saved and registered as '{model_name}'")
                
                
                

        # Prepare results for summary
        model_name = args.model
        cv_results_dict = {
            'rmse_mean': mean_rmse,
            'rmse_std': std_rmse,
            'r2_mean': mean_r2,
            'r2_std': std_r2,
            'finalModel_on_testing_data_r2': test_score
        }

        results = {
            'model_type': args.model,
            'cv_results': cv_results_dict,
            'selected_features': selected_features
        }

        # Step 6: Results Summary
        logger.step("Results Summary", 6)

        end_time = time.time()
        execution_time = format_time_elapsed(start_time, end_time)

        summary = {
            'Model': model_name,
            'RMSE': f"{cv_results_dict.get('rmse_mean', 'N/A'):.3f}",
            'R²': f"{cv_results_dict.get('r2_mean', 'N/A'):.3f}",
            'Features': len(selected_features),
            'Selection Method': args.method,
            'Optimized': args.optimize,
            'Execution Time': execution_time
        }

        logger.results_summary(summary)

        # MLflow final results logging (Workshop 4)
        if args.mlflow:
            # Log execution time and final summary
            mlflow.log_metric("pipeline.execution_time_seconds", end_time - start_time)
            mlflow.set_tag("pipeline.status", "completed")
            mlflow.set_tag("pipeline.best_rmse", f"{mean_rmse:.3f}")
            mlflow.set_tag("pipeline.best_r2", f"{mean_r2:.3f}")
            if test_score is not None:
                mlflow.set_tag("pipeline.final_model_on_testing_data_r2", f"{test_score:.3f}")

        logger.pipeline_complete(end_time - start_time)

        return {
            'results': results,
            'summary': summary,
            'selected_features': selected_features,
            'execution_time': execution_time
        }
        
    # Use except to catch exceptions and fix the problem with try block (by Bamba)
    except Exception as e:
        logger = get_logger()
        logger.error(f"Pipeline failed: {str(e)}")
        traceback.print_exc()  # Print full traceback for debugging

        # Log error to MLflow if active
        if args.mlflow and mlflow.active_run():
            mlflow.set_tag("pipeline.status", "failed")
            mlflow.set_tag("pipeline.error", str(e))

        raise e

    finally:
        # End MLflow run (Workshop 4)
        if args.mlflow and mlflow_run is not None:
            mlflow_run.__exit__(None, None, None)
    
        


def parse_arguments():
    """Parse command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Run Air Quality ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model', type=str, default='linear',
        choices=MODEL_TYPES,
        help='Model type to train'
    )
    
    parser.add_argument(
        '--n-features', type=int, default=15,
        help='Number of features to select'
    )
    
    parser.add_argument(
        '--method', type=str, default='selectkbest',
        choices=['selectkbest', 'rfe'],
        help='Feature selection method'
    )
    
    parser.add_argument(
        '--optimize', action='store_true',
        help='Enable hyperparameter optimization using GridSearchCV'
    )
    
    parser.add_argument(
        '--compare', action='store_true',
        help='Compare multiple models instead of training single model'
    )
     
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose output (deprecated, use --log-level verbose)'
    )
    
    parser.add_argument(
        '--log-level', type=str, default='normal',
        choices=['silent', 'normal', 'verbose'],
        help='Logging level: silent (no output), normal (main steps), verbose (all details)'
    )

    # TODO Add MLflow tracking argument --mlflow (Workshop 4)
    parser.add_argument(
        '--mlflow', action='store_true',
        help='Enable MLflow tracking for the pipeline'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Configure logging level
        if args.verbose:
            # Support legacy --verbose flag
            log_level = LogLevel.VERBOSE
        else:
            log_level = log_level_from_string(args.log_level)
        
        set_log_level(log_level)
        
        # Run pipeline
        run_pipeline(args)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
