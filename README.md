# Early Warning System (EWS) for Corporate Customer Default Prediction

This project develops a machine learning model to predict the probability of default for corporate customers. The final implementation uses AutoGluon for automated machine learning, leveraging its ability to rapidly train and evaluate a diverse set of high-quality models.

## Getting Started

To get a local copy up and running, follow these simple steps.

### Prerequisites

*   Python 3.8+
*   A `requirements.txt` file should be present in the root directory. If not, you can generate one from a working environment using `pip freeze > requirements.txt`.

### Installation & Execution

1.  Clone the repository: `git clone <your-repository-url>`
2.  Navigate to the project directory: `cd EWS`
3.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
4.  Launch Jupyter and open `auto_gluon.ipynb` to run the training and evaluation pipeline.

## Final Workflow: The AutoGluon Pipeline

The finalized pipeline, detailed in `auto_gluon.ipynb`, follows a robust and automated approach to model development and evaluation.

### 1. Data Preparation
- The pipeline starts by loading the `final_khdn.csv` dataset.
- A chronological time-based split is used to create training, validation, and test sets. This ensures a realistic evaluation where the model is trained on past data to predict future outcomes. A suggested split is:
  - **Training Set**: e.g., Data up to December 2023
  - **Validation Set**: e.g., January 2024 - June 2024
  - **Test Set**: e.g., July 2024 onwards

### 2. Automated Model Training with AutoGluon
- **AutoGluon's `TabularPredictor`** is the core of the pipeline. It automates the entire modeling process, including feature engineering, model selection, and hyperparameter tuning.
- The model is configured to optimize for the **F1 score**, which is a suitable metric for imbalanced datasets like default prediction.
- To build a robust and generalizable model, **strong regularization** is applied to the hyperparameters of the base models (LightGBM, CatBoost, XGBoost), preventing overfitting.
- The training is time-limited to 300 seconds and uses the `high_quality` preset for better performance.

### 3. Evaluation and Analysis
- The trained predictor is evaluated on the unseen test set. The final model achieves a **ROC-AUC score of approximately 0.84**.
- **Population Stability Index (PSI)** is calculated to measure the stability of feature distributions between the training and test sets. This is a crucial step to ensure the model's reliability over time.
- **Feature importance** is analyzed to understand which features are most influential in the model's predictions.
- **Accumulated Local Effects (ALE)** plots are generated for the top 10 most important features to interpret their impact on the model's output.

### 4. Deployment
- The best-performing model is saved as a deployment-ready artifact using `predictor.clone_for_deployment()`, creating a clean and lightweight model package in the `ews_khdn_handle4` directory.

## Experimental Journey (`coding_lab.ipynb`)

Before arriving at the final AutoGluon pipeline, a wide range of models and techniques were explored in the `coding_lab.ipynb` notebook. This experimental phase was crucial for understanding the data and identifying promising approaches.

### Models and Techniques Explored:
- **XGBoost with SMOTE**: An initial approach using XGBoost combined with SMOTE (Synthetic Minority Over-sampling Technique) to handle the class imbalance. This involved hyperparameter tuning using Optuna.
- **Random Forest**: A Random Forest classifier was also trained and evaluated, again using techniques to handle class imbalance.
- **Anomaly Detection Algorithms**:
  - **Isolation Forest**: An unsupervised anomaly detection algorithm was used to identify potential defaulters as outliers.
  - **One-Class SVM**: Another anomaly detection technique was tested, trained only on the 'normal' (non-default) data.
- **Deep Learning Models**:
  - **Tabular Transformer**: A custom Transformer-based architecture for tabular data was implemented and trained.
  - **TabNet**: A popular deep learning model for tabular data was also experimented with.

This comprehensive exploration informed the decision to use AutoGluon, which automates the process of finding the best model from a similar set of candidates, providing a robust and efficient solution.
