import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("default_of_credit_card_clients.csv", sep=";")

X = df.drop(["ID", "default payment next month"], axis=1)
y = df["default payment next month"]

cat = X.select_dtypes(include="object").columns
prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelos = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(random_state=42)
}

melhor_modelo = None
melhor_score = 0

for nome, modelo in modelos.items():
    pipe = Pipeline([
        ("prep", prep),
        ("model", modelo)
    ])

    pipe.fit(X_train, y_train)

    score = accuracy_score(y_test, pipe.predict(X_test))
    print(f"{nome}: {score:.4f}")

    if score > melhor_score:
        melhor_score = score
        melhor_modelo = pipe

print(f"\nMelhor modelo: {type(melhor_modelo.named_steps['model']).__name__}")
print(f"Acurácia: {melhor_score:.4f}")

cliente = X_test.iloc[[0]]

classe = melhor_modelo.predict(cliente)[0]
prob = melhor_modelo.predict_proba(cliente)[0]

print("\nResultado da inferência")
print("Default:", classe)
print("Probabilidade Não Default:", round(prob[0], 4))
print("Probabilidade Default:", round(prob[1], 4))