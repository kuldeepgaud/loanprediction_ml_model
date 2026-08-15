from src.data_ingestion import load_data
from src.data_preprocessing import preprocessing
from src.model_builder import model_builder
from src.model_predictor import model_prediction
from src.model_evaluator import evaluate_model


def main():

    # =====================================================
    # Step 1: Load Data
    # =====================================================
    print("Loading dataset...")

    df = load_data()

    print("Dataset Shape:", df.shape)

    # =====================================================
    # Step 2: Preprocessing
    # =====================================================
    print("\nPreprocessing data...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = preprocessing(df)

    print("X_train Shape:", X_train.shape)
    print("X_test Shape:", X_test.shape)

    # =====================================================
    # Step 3: Build AutoML Model
    # =====================================================
    print("\nTraining AutoML model...")

    automl = model_builder(
        X_train,
        y_train
    )

    # =====================================================
    # Step 4: Display Best Model
    # =====================================================
    print("\n===================================")
    print("BEST MODEL")
    print("===================================")

    print("Best Estimator:", automl.best_estimator)
    print("Best Configuration:", automl.best_config)
    print("Best Loss:", automl.best_loss)

    # =====================================================
    # Step 5: Prediction
    # =====================================================
    print("\nGenerating predictions...")

    y_pred = model_prediction(
        automl,
        X_test
    )

    # =====================================================
    # Step 6: Evaluation
    # =====================================================
    evaluate_model(
        y_test,
        y_pred
    )


if __name__ == "__main__":
    main()