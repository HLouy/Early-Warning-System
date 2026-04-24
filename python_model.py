import mlflow
import pandas as pd
import joblib
from autogluon.tabular import TabularPredictor

class AutoGluonModel(mlflow.pyfunc.PythonModel):
    """
    Custom MLflow model wrapper for the AutoGluon TabularPredictor.
    """
    def load_context(self, context):
        """
        This method is called when loading an MLflow model.
        It loads the AutoGluon predictor and the list of stable features.
        """
        # Load the AutoGluon predictor from the specified artifact path
        self.predictor = TabularPredictor.load(context.artifacts["predictor"])
        # Load the list of stable features
        self.features = joblib.load(context.artifacts["features"])

    def predict(self, context, model_input):
        """
        This method is called for inference.
        It takes a pandas DataFrame and returns the model's predictions.
        Args:
            context: The MLflow context.
            model_input (pd.DataFrame): The input data for prediction.
        Returns:
            A pandas DataFrame with the prediction probabilities.
        """
        # Ensure only the stable features are used for prediction
        data_filtered = model_input[self.features]
        # Get prediction probabilities for the positive class (class 1)
        predictions = self.predictor.predict_proba(data_filtered, as_pandas=True)
        # Return the probability of the positive class
        return predictions[[1]]
