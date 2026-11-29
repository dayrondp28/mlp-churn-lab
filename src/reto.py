import time

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset, prepare_data
from src.evaluate import evaluate
from src.model import build_model

df = load_dataset("data/customer_churn.csv")
X, y = prepare_data(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

resultados = []
for arq in [(8,), (16, 8), (32, 16, 8)]:
    model = build_model(arq)
    inicio = time.time()
    model.fit(X_train, y_train)
    tiempo = time.time() - inicio

    mlp = model.named_steps["mlp"]
    parametros = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)

    resultados.append(
        {
            "arquitectura": str(arq),
            "accuracy_train": round(evaluate(model, X_train, y_train), 4),
            "accuracy_test": round(evaluate(model, X_test, y_test), 4),
            "tiempo_seg": round(tiempo, 2),
            "parametros": parametros,
        }
    )

print(pd.DataFrame(resultados).to_string(index=False))