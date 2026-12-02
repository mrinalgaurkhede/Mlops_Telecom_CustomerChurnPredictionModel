from sklearn.ensemble import RandomForestClassifier
from src.logger import logger
import time

def model_build(X_train_resample, X_test_transform,
                y_train_resample, y_test):
    try:
        logger.info("Model Building Process Started")

        start_time = time.time()
        logger.info(f"X_train_resample Shape: {X_train_resample.shape}")
        logger.info(f"y_train_resample Shape: {y_train_resample.shape}")

        logger.info("Initializing Random Forest Classifier")

        model = RandomForestClassifier()
        logger.info("Training Random Forest Classifier")

        model.fit(
            X_train_resample,
            y_train_resample
        )

        end_time = time.time()
        training_time = end_time - start_time

        logger.info("Model Training Completed Successfully")
        logger.info(f"Training Time: {training_time:.2f} seconds")

        logger.info("Model Building Process Completed")

        return model

    except Exception as e:
        logger.exception(f"Error occurred during Model Building: {e}")
    raise