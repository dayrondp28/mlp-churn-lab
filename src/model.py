from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(hidden_layer_sizes=(16, 8)):
    """MLP con escalado de datos incluido."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation="relu",
                    max_iter=500,
                    random_state=42,
                ),
            ),
        ]
    )