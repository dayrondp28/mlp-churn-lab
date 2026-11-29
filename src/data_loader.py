import pandas as pd


def load_dataset(path):
    """Carga el CSV del dataset."""
    return pd.read_csv(path)


def prepare_data(df):
    """Limpia el dataset y devuelve X (variables) e y (Churn: 0/1)."""
    df = df.copy()

    # customerID es solo un identificador: no sirve para predecir
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges viene como texto y tiene espacios vacios
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()

    # Variable objetivo: Yes -> 1, No -> 0
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])

    # Variables de texto -> columnas numericas (One-Hot)
    X = pd.get_dummies(X, drop_first=True)
    return X, y