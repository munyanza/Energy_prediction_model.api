import pandas as pd 
import joblib 
import mlflow.sklearn
import mlflow 
import shap
import yaml 
import logging 
import numpy as np
import matplotlib.pyplot as plt 

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline 
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)



# ================= LOGGING ==================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)



# =============== LOAD CONFIG FILE ====================

def load_config(config_path):

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config 



# =================== LOAD DATASET =================

def load_dataset(file_path):

    # Load dataset
    df = pd.read_csv(file_path)
    logging.info(f"Dataset shape: {df.shape}")

    
    # missing values
    missing = df.isnull().sum()
    if (missing > 0).any():
        logging.info(f"Missing values: {missing[missing > 0]}")
    else:
        logging.info("No missing values found")

    # duplicated rows 
    duplicated = df.duplicated().sum()
    if duplicated > 0:
        logging.info(f"Duplicated rows: {duplicated}")

        df = df.drop_duplicates()
    else:
        logging.info(f"No duplicated rows")
    

    return df 




# =================== BUILD PIPELINE ====================

def build_pipeline(config):

    numerical_cols = config['columns']['numerical_cols']
    categorical_cols = config['columns']['categorical_cols']

    categorical_transformer = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    numerical_transformer = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('cat', categorical_transformer, categorical_cols),
        ('num', numerical_transformer, numerical_cols)
    ])
    
    return preprocessor, numerical_cols, categorical_cols


# ================== FEATURE NAMES ====================

def get_features_names(preprocessor, numerical_cols, categorical_cols):

    num_features = numerical_cols

    cat_transformer = preprocessor.named_transformers_['cat']
    cat_encoder = cat_transformer.named_steps['onehot']
    cat_features = cat_encoder.get_feature_names_out(categorical_cols)

    all_features = list(num_features) + list(cat_features)

    return all_features




# ===================== MAIN ========================

def main():

    config = load_config(config_path='/home/munyanza/Documents/_MODELS_/Energy/config.yaml')

    df = load_dataset(file_path='/home/munyanza/Documents/_MODELS_/Energy/data/test_energy_data.csv')

    X = df.drop(columns=config['target'])
    y = df[config['target']]
    logging.info(f"Features shape: {X.shape}")
    logging.info(f"Target shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['test_size'],
        random_state=config['random_state']
    )

    preprocessor, numerical_cols, categorical_cols = build_pipeline(config)

    logging.info("Start MLflow run")

    with mlflow.start_run():

        model_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor',RandomForestRegressor())
        ])

        model_pipeline.fit(X_train, y_train)

        prediction = model_pipeline.predict(X_test)

        r2 = r2_score(y_test, prediction)
        mae = mean_absolute_error(y_test, prediction)
        mse = mean_squared_error(y_test, prediction)
        rmse = np.sqrt(mse)

        logging.info(f"R2: {r2:.4f}")
        logging.info(f"MAE: {mae:.4f}")
        logging.info(f"MSE: {mse:.4f}")
        logging.info(f"RMSE: {rmse:.4f}")

        mlflow.log_metric("R2", r2)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.sklearn.log_model(model_pipeline, "rf_regressor")


        joblib.dump(model_pipeline, config['model_save_path'])

        feature_names = get_features_names(preprocessor, numerical_cols, categorical_cols)
        logging.info(f"Number of features: {len(feature_names)}")
        logging.info(f"Sample feature names: {feature_names[:5]}...")

        X_test_transformed = preprocessor.transform(X_test)
        X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)

        lr_model = model_pipeline.named_steps['regressor']

        explainer = shap.TreeExplainer(lr_model, X_test_transformed_df)
        shap_values = explainer.shap_values(X_test_transformed_df)

        shap.summary_plot(shap_values, X_test_transformed_df,show=False)
        plt.savefig("shap_summary.png", bbox_inches='tight')

        plt.close()


if __name__ == "__main__":
    main()


        





