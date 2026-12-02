
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.logger import logger


def model_evaluate(y_test, y_pred, y_prob=None):

    try:
        logger.info("Model Evaluation Process Started.....")

        # Classification Report
        score = classification_report(y_test, y_pred)
        logger.info(f"Classification Report:\n{score}")

        # Confusion Matrix
        matrix = confusion_matrix(y_test, y_pred)
        logger.info(f"Confusion Matrix:\n{matrix}")

        # Evaluation Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label='Yes')
        recall = recall_score(y_test, y_pred, pos_label='Yes')
        f1 = f1_score(y_test, y_pred, pos_label='Yes')

        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1 Score: {f1:.4f}")

        # ROC-AUC Score
        if y_prob is not None:
            auc = roc_auc_score(y_test, y_prob)
            logger.info(f"ROC-AUC Score: {auc:.4f}")
        else:
            logger.warning(
                "ROC-AUC skipped because predicted probabilities were not provided."
            )

        logger.info("Model Evaluation Completed Successfully....")

        return score

    except Exception as e:
        logger.exception(f"Error in model_evaluation: {e}")
        raise
