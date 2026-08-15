from src.data_ingestion import load_data
from src.data_preprocessing import preprocessing
from src.model_builder import model_builder
from src.model_predictor import model_prediction
from src.model_evaluator import evaluate_model


def main():

    # Load data
    df = load_data()
    print("Dataset Shape:", df.shape)
    

    # Preprocess data
    X_train, X_test, y_train, y_test, preprocessor = preprocessing(df)

    # Train model
    automl = model_builder(X_train, y_train)

    print("\nBest Model:", automl.best_estimator)
    print("Best Configuration:", automl.best_config)
    print("Best Loss:", automl.best_loss)

    # Make predictions
    y_pred = model_prediction(automl, X_test)

    # Evaluate model
    evaluate_model(y_test, y_pred)


if __name__ == "__main__":
    main()