# Predicción de abandono (churn) y segmentación de clientes bancarios

Análisis de 10.000 clientes de un banco para **anticipar quién está por irse** y **agrupar a los clientes en perfiles** sobre los que diseñar acciones de retención.

📓 [Ver el notebook completo](Churn_Banco.ipynb)

## Resultados principales

- Cerca del **20 %** de los clientes abandona el banco.
- El modelo elegido (**XGBoost**) detecta el **74 %** de los abandonos en test, con una precisión del 49 %.
- Las variables que más pesan son la **edad** y la **cantidad de productos**.
- El segmento de **mayor riesgo** son los clientes de unos 60 años: **42 %** de abandono.

| Métrica (test) | XGBoost |
|---|---|
| Recall | 0,74 |
| Precisión | 0,49 |
| F1 | 0,59 |
| ROC-AUC | 0,86 |
| PR-AUC | 0,70 |

![Tasa de abandono por variable](img/abandono_por_variable.png)

## Metodología

1. **Exploración y limpieza:** calidad de datos, análisis univariado y bivariado, tratamiento de valores atípicos.
2. **Modelos supervisados:** regresión logística, árbol de decisión, Random Forest, Gradient Boosting, XGBoost y KNN, con `GridSearchCV` y validación cruzada estratificada.
3. **Interpretación:** matriz de confusión e importancia por permutación.
4. **Segmentación:** K-Prototypes, clustering jerárquico con distancia de Gower, K-means, GMM, DBSCAN y PCA.

![Importancia de las variables](img/importancia_variables.png)

![Matriz de confusión](img/matriz_confusion.png)

## Perfiles de clientes (K-Prototypes, k = 6)

| Perfil | Clientes | Abandono | Estrategia sugerida |
|---|---|---|---|
| Mayores (unos 60 años) | 10,5 % | **42 %** | Retención prioritaria y productos para la etapa de retiro |
| Antiguos con un producto | 19,3 % | 24 % | Fidelizar y ofrecer un segundo producto |
| Nuevos con un producto | 18,9 % | 22 % | Acompañar la incorporación |
| Con saldo y varios productos | 18,4 % | 21 % | Cuidar el vínculo |
| Sin saldo, ingresos bajos | 16,8 % | 11 % | Productos de ahorro accesibles |
| Sin saldo, ingresos altos | 16,1 % | 10 % | Incentivar depósitos e inversión |

El *silhouette* es bajo: no son grupos naturales bien separados, sino una división útil para planificar acciones.

## Limitaciones y próximos pasos

- El modelo identifica perfiles de riesgo, pero no predice *cuándo* se irá un cliente.
- El umbral de decisión (0,5) podría ajustarse según el costo de cada acción de retención y de cada abandono.
- Conviene investigar por qué abandonan tanto los clientes con 3 o 4 productos.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook Churn_Banco.ipynb
```

También se puede abrir en Google Colab. Los datos (`Churn_Modelling.csv`) se descargan automáticamente desde [este repositorio público](https://github.com/dsrscientist/dataset3).

## Tecnologías

Python · pandas · scikit-learn · XGBoost · kmodes · gower · matplotlib · seaborn
