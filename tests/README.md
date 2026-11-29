# Laboratorio MLP - Predicción de Churn

Curso: Sistemas Inteligentes - Tercera unidad
Dataset: Telco Customer Churn (IBM)
Modelo: Perceptrón Multicapa (MLPClassifier de Scikit-Learn)

## Cómo ejecutar
```
pip install -r requirements.txt
python -m src.main
python -m src.reto
pytest --cov=src
```

## Resultados del Reto MIT

| Arquitectura | Acc. train | Acc. test | Tiempo (s) | Parámetros |
|---|---|---|---|---|
| (8,) | 0.8143 | 0.7943 | 0.65 | 257 |
| (16, 8) | 0.8397 | 0.7706 | 1.26 | 641 |
| (32, 16, 8) | 0.9057 | 0.7597 | 2.64 | 1665 |

**Arquitectura elegida para producción: (8,).** Tiene el mejor accuracy en test (0.7943), el menor tiempo de entrenamiento (0.65 s), solo 257 parámetros y la menor diferencia entre train y test (0.02). Las redes más grandes mejoran en entrenamiento pero empeoran en test, es decir, sufren overfitting sin aportar valor. Una red simple es además más fácil de mantener y explicar.

## Preguntas de análisis

1. **Perceptrón simple vs multicapa:** el simple tiene una sola neurona y solo separa datos con una línea recta. El multicapa tiene capas ocultas y aprende relaciones no lineales.
2. **Función de las capas ocultas:** extraen y combinan características de los datos, lo que permite modelar patrones complejos.
3. **Por qué ReLU:** es simple y rápida de calcular, y evita que el gradiente se desvanezca, por lo que la red entrena mejor.
4. **Más neuronas:** aumenta la capacidad y los parámetros, pero sube el tiempo de entrenamiento y el riesgo de overfitting. La red (32,16,8) llegó a 0.9057 en train y solo 0.7597 en test.
5. **Overfitting:** el modelo memoriza el entrenamiento y falla con datos nuevos. Se nota cuando el accuracy de train es mucho mayor que el de test.
6. **Por qué stratify=y:** mantiene la misma proporción de clientes que abandonan en los conjuntos de entrenamiento y prueba. Es importante porque Churn está desbalanceado.

## Estructura
- `src/`: código fuente (carga de datos, modelo, evaluación)
- `tests/`: pruebas unitarias con pytest
- `.github/workflows/ci.yml`: pipeline de GitHub Actions