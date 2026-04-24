import mlflow
import os
import joblib
from python_model import AutoGluonModel

# --- Configuration ---
# For local tracking, it can be a file path: "file:/path/to/mlruns"
# For a remote server, it will be an HTTP URI: "http://<your-server-ip>:5000"
MLFLOW_TRACKING_URI = "http://<your-server-ip>:5000"  #"file:/path/to/mlruns"
# Paths to the artifacts from your training pipeline
DEPLOYMENT_MODEL_PATH = 'deploy_model'
STABLE_FEATURES_PATH = 'stable_features.pkl'
# Name for the model in the MLflow Model Registry
REGISTERED_MODEL_NAME = "EWS-Corporate-Default-Predictor"

def deploy_to_mlflow():
    """
    Logs the trained AutoGluon model and its artifacts to an MLflow tracking server.
    """
    print(f"Setting MLflow tracking URI to: {MLFLOW_TRACKING_URI}")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print("Starting MLflow run...")
    with mlflow.start_run() as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        # --- Define Artifacts ---
        # This dictionary maps the artifact names to their local paths.
        # These paths will be used by the `AutoGluonModel` wrapper to load the model.
        artifacts = {
            "predictor": DEPLOYMENT_MODEL_PATH,
            "features": STABLE_FEATURES_PATH
        }
        print("Logging model to MLflow...")
        # Log the custom Python model
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=AutoGluonModel(),
            artifacts=artifacts,
            code_path=["python_model.py"],  # Include the wrapper script
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        print("\n--- Model Deployment Summary ---")
        print(f"Model Name: {REGISTERED_MODEL_NAME}")
        print(f"Run ID: {run.info.run_id}")
        print("Artifacts logged:")
        for name, path in artifacts.items():
            print(f"  - {name}: {path}")
        print("\nDeployment to MLflow complete!")
        print(f"View your model in the MLflow UI at: {MLFLOW_TRACKING_URI}")

if __name__ == "__main__":
    if not os.path.exists(DEPLOYMENT_MODEL_PATH):
        print(f"Error: Deployment model path not found at '{DEPLOYMENT_MODEL_PATH}'")
        print("Please run the training pipeline first to generate the model.")
    elif not os.path.exists(STABLE_FEATURES_PATH):
        print(f"Error: Stable features file not found at '{STABLE_FEATURES_PATH}'")
    else:
        deploy_to_mlflow()
