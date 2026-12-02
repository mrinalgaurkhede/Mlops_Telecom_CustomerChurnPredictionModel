from src.logger import logger

def model_predict(model, X_test_transform):
    try:
        logger.info("Model Prediction Process Started.....")

        # Predict class labels using unseen data
        y_pred = model.predict(X_test_transform)

        # Predict probabilities for each class
        y_prob = model.predict_proba(X_test_transform)

        # Extract probability of Churn = Yes
        yes_index = list(model.classes_).index('Yes')
        y_prob = y_prob[:, yes_index]

        logger.info("Model Prediction Completed Successfully....")

        return y_pred, y_prob

    except Exception as e:
        logger.exception(f"Error in model_predict: {e}")
        raise
