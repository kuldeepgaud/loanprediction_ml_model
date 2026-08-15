from flaml import AutoML


def model_builder(X_train, y_train):

    automl = AutoML()

    automl.fit(
        X_train=X_train,
        y_train=y_train,
        task="classification",
        time_budget=300,
        metric="accuracy"
    )

    return automl