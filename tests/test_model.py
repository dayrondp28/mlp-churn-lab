import pandas as pd

from src.data_loader import prepare_data
from src.model import build_model


def test_model_creation():
    model = build_model()
    assert model is not None


def test_prepare_data_limpia_y_codifica():
    df = pd.DataFrame(
        {
            "customerID": ["a", "b", "c"],
            "tenure": [1, 2, 3],
            "TotalCharges": ["10.5", " ", "30"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "Churn": ["Yes", "No", "No"],
        }
    )
    X, y = prepare_data(df)
    assert "customerID" not in X.columns
    assert len(X) == 2  # se elimino la fila con TotalCharges vacio
    assert set(y.unique()) <= {0, 1}


def test_model_entrena_y_predice():
    X = pd.DataFrame({"a": [0, 1, 0, 1, 0, 1, 0, 1], "b": [1, 0, 1, 0, 1, 0, 1, 0]})
    y = [0, 1, 0, 1, 0, 1, 0, 1]
    model = build_model((4,))
    model.fit(X, y)
    assert len(model.predict(X)) == 8