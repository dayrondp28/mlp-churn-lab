from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset, prepare_data
from src.evaluate import evaluate
from src.model import build_model

df = load_dataset("data/customer_churn.csv")
X, y = prepare_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y,
)

model = build_model()
model.fit(X_train, y_train)

accuracy = evaluate(model, X_test, y_test)
print(f"Accuracy: {accuracy:.4f}")