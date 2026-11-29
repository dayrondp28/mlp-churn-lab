from sklearn.metrics import accuracy_score


def evaluate(model, x_test, y_test):
    predictions = model.predict(x_test)
    return accuracy_score(y_test, predictions)