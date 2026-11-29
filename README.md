# Laboratorios de Sistemas Inteligentes: Perceptrón Multicapa (MLP)

**Curso:** Sistemas Inteligentes, tercera unidad

**Estudiante:** Dayron Diaz Pizarro

Este repositorio tiene dos laboratorios:

1. Laboratorio 1: proyecto MLP para predecir Churn (Telco Customer Churn).
2. Laboratorio 2: notebook MLP con Bank Marketing (UCI).

---

## Laboratorio 1: MLP para predicción de Churn

**Dataset:** Telco Customer Churn (IBM, Kaggle), guardado en `data/customer_churn.csv`

**Modelo:** Perceptrón Multicapa (MLPClassifier de Scikit-Learn)

### Cómo ejecutar

```
pip install -r requirements.txt
python -m src.main
python -m src.reto
pytest --cov=src
```

### Resultados del Reto MIT

| Arquitectura | Acc. train | Acc. test | Tiempo (s) | Parámetros |
|---|---|---|---|---|
| (8,) | 0.8143 | 0.7943 | 0.65 | 257 |
| (16, 8) | 0.8397 | 0.7706 | 1.26 | 641 |
| (32, 16, 8) | 0.9057 | 0.7597 | 2.64 | 1665 |

**Arquitectura elegida para producción: (8,).** Tiene el mejor accuracy en test (0.7943), el menor tiempo de entrenamiento (0.65 s), solo 257 parámetros y la menor diferencia entre train y test (0.02). Las redes más grandes mejoran en entrenamiento pero empeoran en test, es decir, sufren overfitting sin aportar valor. Una red simple es además más fácil de mantener y explicar.

### Preguntas de análisis

1. **Perceptrón simple vs multicapa:** el simple tiene una sola neurona y solo separa datos con una línea recta. El multicapa tiene capas ocultas y aprende relaciones no lineales.
2. **Función de las capas ocultas:** extraen y combinan características de los datos, lo que permite modelar patrones complejos.
3. **Por qué ReLU:** es simple y rápida de calcular, y evita que el gradiente se desvanezca, por lo que la red entrena mejor.
4. **Más neuronas:** aumenta la capacidad y los parámetros, pero sube el tiempo de entrenamiento y el riesgo de overfitting. La red (32,16,8) llegó a 0.9057 en train y solo 0.7597 en test.
5. **Overfitting:** el modelo memoriza el entrenamiento y falla con datos nuevos. Se nota cuando el accuracy de train es mucho mayor que el de test.
6. **Por qué stratify=y:** mantiene la misma proporción de clientes que abandonan en los conjuntos de entrenamiento y prueba. Es importante porque Churn está desbalanceado.

### Estructura

- `src/`: código fuente (carga de datos, modelo, evaluación)
- `tests/`: pruebas unitarias con pytest
- `.github/workflows/ci.yml`: pipeline de GitHub Actions

---

## Laboratorio 2: MLP con Bank Marketing (UCI)

Notebook: `Laboratorio_UCV_MLP_Bank_Marketing_UCI.ipynb` (ejecutado en Google Colab).

### Resultados del modelo (16, 8)

| Métrica | Valor |
|---|---|
| Accuracy | 0.9005 |
| Precision | 0.6184 |
| Recall | 0.3900 |
| F1-score | 0.4784 |

### Comparación de arquitecturas

| Arquitectura | Accuracy | Precision | Recall | F1-score | Iteraciones |
|---|---|---|---|---|---|
| (8,) | 0.9028 | 0.6466 | 0.3724 | 0.4726 | 16 |
| (16, 8) | 0.9005 | 0.6184 | 0.3900 | 0.4784 | 14 |
| (32, 16, 8) | 0.9053 | 0.6252 | 0.4751 | 0.5399 | 31 |

### Arquitectura elegida

Elegiría la arquitectura (32, 16, 8). El accuracy de las tres redes es casi igual (entre 0.9005 y 0.9053), así que ahí no hay mucha diferencia. Lo que sí cambia es la clase yes, que es la que le interesa al banco: la red (32, 16, 8) llega a un recall de 0.4751 y un F1 de 0.5399, mientras que la (8,) se queda en 0.3724 y 0.4726. Es decir que detecta más clientes que sí aceptarían el depósito.

No me fijé solo en la métrica. En simplicidad la red (8,) gana, porque es más pequeña, más fácil de explicar y entrena en menos iteraciones (16 contra 31). En interpretabilidad ninguna de las tres se puede explicar fácilmente, aunque la más chica es un poco más sencilla de justificar. En sobreajuste, el notebook solo calcula las métricas con los datos de prueba, así que no puedo medir directamente la diferencia con entrenamiento. Lo que sí hay es early stopping activado, que ayuda a que la red no se pase de entrenamiento. Por eso, si fuera el ingeniero del banco, implementaría la (32, 16, 8), pero antes confirmaría la mejora con validación cruzada y dejaría la (8,) como opción de respaldo.

### Preguntas de análisis

**1. ¿Qué diferencia existe entre un perceptrón simple y un perceptrón multicapa?**

El perceptrón simple tiene una sola neurona y solo puede separar los datos con una línea recta. El multicapa tiene una o más capas ocultas entre la entrada y la salida y se entrena con backpropagation, por eso puede aprender relaciones que no son lineales.

**2. ¿Qué función cumplen las capas ocultas?**

Las capas ocultas combinan las variables de entrada y van sacando características nuevas. Con eso la red puede representar patrones más complejos que los que se ven directo en los datos, y es lo que le da la capacidad de aprender relaciones no lineales.

**3. ¿Por qué fue necesario convertir variables categóricas a variables numéricas?**

Porque la red neuronal hace operaciones con números (multiplica por pesos y suma), y un texto como management o married no se puede usar así. Por eso usé OneHotEncoder en las 9 variables categóricas, que crea una columna de 0 y 1 por cada categoría sin inventar un orden entre ellas. La variable objetivo también la pasé a números con LabelEncoder (no = 0, yes = 1).

**4. ¿Por qué se estandarizan las variables numéricas antes de entrenar una red neuronal?**

Porque las variables están en escalas muy distintas. Por ejemplo, balance tiene valores de miles y age de unas pocas decenas. Si no se estandarizan, las de valores grandes dominan el entrenamiento y la red aprende más lento o de forma inestable. Con StandardScaler todas quedan con media 0 y desviación 1.

**5. ¿Qué significa hidden_layer_sizes=(16, 8)?**

Significa que la red tiene dos capas ocultas: la primera con 16 neuronas y la segunda con 8. La entrada son las variables ya procesadas y la salida es una neurona que decide si el cliente es no o yes.

**6. ¿Qué métrica considera más importante para este caso: accuracy, precision, recall o F1-score? Justifique.**

Considero más importante el F1-score, mirando sobre todo el recall de la clase yes. El accuracy engaña porque el dataset está desbalanceado: 88.3% de los clientes dijo no, entonces un modelo que siempre responda no ya tendría cerca de 0.88, y el mío sacó 0.9005. Mi modelo tiene un recall de 0.39, o sea que de los 1587 clientes que sí aceptaron solo encontró 619 y dejó pasar 968. Para el banco lo que importa es encontrar a los que aceptan sin llamar a demasiados que no, y el F1 junta precision y recall.

**7. ¿Qué riesgos existen si el banco usa este modelo para tomar decisiones comerciales reales?**

El primero es que se equivoca bastante con los clientes que sí aceptarían: en la matriz de confusión 968 clientes que sí querían el depósito fueron clasificados como no y no se les llamaría, y 382 clientes recibirían una llamada sin interés. Otro riesgo es que la variable duration (duración de la llamada) solo se conoce cuando la llamada ya terminó, así que en un uso real no se podría tener antes de llamar y el rendimiento sería menor al que mostré. También hay que tener cuidado con el desbalance de los datos, con que los datos de campañas pasadas se vuelvan viejos, y con usar datos personales de los clientes como edad o trabajo para decidir a quién se le ofrece un producto.

**8. ¿Por qué un modelo más grande no siempre es mejor?**

Porque más neuronas significan más parámetros, más tiempo de entrenamiento y más riesgo de sobreajuste, y la red es más difícil de explicar. En mi experimento se vio: la red (16, 8) es más grande que la (8,) y sacó un accuracy y una precision menores (0.9005 contra 0.9028 y 0.6184 contra 0.6466). Solo la más grande, (32, 16, 8), mejoró el recall y el F1, así que el tamaño ayuda solo si el problema lo necesita.

### Conclusión

En este laboratorio entrené un perceptrón multicapa con el dataset Bank Marketing de UCI para predecir si un cliente acepta un depósito a plazo. La red de (16, 8) sacó un accuracy de 0.9005, pero un recall de solo 0.39 en la clase yes, porque el dataset está muy desbalanceado (88.3% no y 11.7% yes). Por eso el accuracy no basta y es mejor mirar el F1 y el recall. Al comparar tres arquitecturas, la (32, 16, 8) fue la que mejor encontró a los clientes que aceptan (recall 0.4751 y F1 0.5399). Aun así la mejoraría con validación cruzada y otras técnicas de balanceo antes de usarla en el banco.
