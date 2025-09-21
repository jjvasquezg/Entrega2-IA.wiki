
# 1) Análisis preliminar del problema

## a) Tipo de problema y *target*

- **Target (variable objetivo)**: `Price_euros` (detectada como la última columna y con semántica clara de “precio”).
- **Tipo de problema**: **Regresión**.
- **Justificación**: `Price_euros` es **numérica continua** con **791 valores distintos** en **1303 filas**; no corresponde a clases discretas sino a un valor monetario a predecir.

## b) Tipos de variables

*(Con base en los `dtypes` y el contenido; en algunos casos requieren limpieza para modelado.)*

- **Numéricas (tal como vienen)**  
  - `Inches` (tamaño de pantalla en pulgadas)  
  - `Price_euros`  
  - `laptop_ID` (identificador; **no informativa** para el modelo)

- **Categóricas / texto**  
  - `Company` (marca), `Product` (modelo), `TypeName` (tipo de equipo), `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight` (trae sufijo **kg**)

- **Variables que conviene transformar (para volverlas numéricas o separar componentes)**  
  - `Ram` → **`Ram_GB`** (extraer el entero en GB).  
  - `Weight` → **`Weight_kg`** (float en kilogramos).  
  - `ScreenResolution` → **`ScreenWidth`**, **`ScreenHeight`** (píxeles) y **`Touchscreen`** (booleana).  
  - `Memory` suele contener combinaciones de HDD/SSD/Flash; conviene **parsearla** en columnas como **`SSD_GB`**, **`HDD_GB`**, etc. *(no se modeló aún, pero es recomendable).*  

> **Nota**: los conteos de cardinalidad (p. ej., `Company`: **19**, `TypeName`: **6**, `OpSys`: **9**) se muestran en las tablas exploradas.

## c) Protocolo de adquisición / generación de datos

Este dataset pertenece a la familia de **“Laptop Price”** usados con frecuencia en Kaggle/Repos, con columnas como `Company`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight`, `Price_euros`.  
Haciendo un analisis de las variables, estas pueden representar entradas de catálogo pertenecientes a las diferentes tiendas, de este data set existen versiones “uncleaned/cleaned”: conjuntos **raspados** de tiendas online y luego **limpiados/procesados por la comunidad** (tipos, unidades, combinación de memorias, etc.). Por lo tanto es un conjunto de datos manipulado y modificado multiples veces y no se define un origen principal para este.

- **Referencias**  
 
  - Kaggle · https://www.kaggle.com/muhammetvarl, https://www.kaggle.com/datasets/muhammetvarl/laptop-price

---

# 2) EDA (Exploratory Data Analysis)

El análisis exploratorio de datos (EDA) fue realizado sobre el dataset proporcionado. A continuación se presentan los hallazgos clave, acompañados por las figuras generadas.

## Distribuciones y Estadísticos Descriptivos

![Distribuciones numéricas](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_1.png)

- **Inches**: picos en 13.3", 14", 15.6" y 17.3", consistente con la oferta comercial.
- **Ram_GB**: predominancia de 8GB, 4GB y 16GB.
- **Weight_kg**: concentración en torno a 1.3–2.6 kg, con algunos outliers.
- **ScreenWidth**: picos en 1366px y 1920px.
- **ScreenHeigth**: picos en 768px y 1080px.
- **Price_euros**: distribución sesgada a la izquierda, concentrada entre 200–2000€ con algunos valores por fuera del umbral.

## Distribución de Variables Categóricas

![Distribución Company](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_2.png)

- **Company**: dominan Dell y Lenovo, seguidos por HP, Asus y Acer.

![Distribución TypeName](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_3.png)

- **TypeName**: predominan Notebook, Gaming y Ultrabook.

![Distribución OpSys](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_4.png)

- **OpSys**: Windows 10 domina, seguido por No OS y Linux.

Estas variables categóricas son clave para codificación (one-hot, target encoding) en tareas de ML.

## Correlaciones entre Variables Numéricas

![Matriz de correlación](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_5.png)

- **RAM (0.74)** y **resolución (ScreenWidth 0.56, ScreenHeight 0.55)** tienen alta correlación con el precio.
- **Weight_kg (0.21)** y **Inches (0.23)** tienen correlaciones débiles, indicando una relación menos directa.

Implicación: Variables como RAM y resolución son buenos candidatos para modelos predictivos.

## Relación entre Predictoras y Precio (Target)

![Precio vs RAM](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_6.png)

- Tendencia escalonada: mayor RAM → mayor precio.

![Precio vs ScreenWidth](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_7.png)

- Resoluciones mayores (2560, 2880, 3840) están asociadas a precios elevados.

![Precio vs Peso](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_8.png)

- Relación poco clara; modelos costosos existen tanto en segmentos livianos como pesados.

## Promedios y resumen estadístico

![Promedio por marcas](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_9.png)

- **Apple, Razer, MSI** presentan los precios medios más altos.
- **Acer, Lenovo, HP** tienen precios más bajos en promedio.

Esto respalda que la **marca** es un fuerte diferenciador en el precio.

![Resumen Estadístico](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_10.png)

- Variables estádisticas generadas por el script.

## Calidad de Datos y Preprocesamiento

- No se encontraron **valores faltantes**.
- Columnas como **Memory, Cpu, Gpu, ScreenResolution** requieren normalización y parseo.

Este análisis establece las bases para una modelización efectiva y guía decisiones de limpieza, transformación y selección de variables.

---

# 3) Procesamiento de datos

Todo el procesamiento se encuentra en el código [DNN.py](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Codes/DNN.py).  

- Durante el desarrollo del proyecto, se aplicaron buenas prácticas para preparar los datos antes del entrenamiento de los modelos. Esto incluyó el tratamiento de datos faltantes, la conversión adecuada de información categórica y la adaptación de las variables para facilitar su análisis. Además, se diseñó un flujo automatizado para procesar los datos de forma coherente, utilizando herramientas apropiadas.

- El conjunto de datos fue cuidadosamente dividido en subconjuntos para entrenamiento, validación y prueba, siguiendo una estrategia que permite evaluar adecuadamente el desempeño de los modelos.

---

# 4) Entrenamiento de modelos

El entrenamiento de cada modelo está incluido también en [DNN.py](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Codes/DNN.py).

Los parámetros seleccionados representan un punto de partida sólido para el entrenamiento de los modelos: 

- En el caso de **kNN**, el uso de `n_neighbors=5` junto con `weights='distance'` permite asignar mayor relevancia a los vecinos más cercanos, reduciendo el impacto del ruido y mejorando la capacidad de generalización.  

- Para el **Random Forest**, la elección de `n_estimators=200` equilibra precisión y eficiencia computacional, asegurando suficiente diversidad entre árboles sin generar un costo excesivo de entrenamiento.  

- Finalmente, en la **DNN**, la combinación de inicialización *He Normal*, capas con **BatchNormalization**, activaciones **ReLU**, regularización mediante **Dropout** y **L2**, junto con un **learning rate de 0.01**, **batch_size=128** y **200 épocas**, proporciona un entrenamiento estable y controlado frente al sobreajuste.  

Si bien estos hiperparámetros pueden no ser los óptimos globales, constituyen configuraciones coherentes con la naturaleza del dataset y sirven como base confiable.

## Tabla Comparativa

![Tabla Comparativa](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Comparative.png) 

## ¿Cuál modelo tuvo mejor desempeño?

- El mejor modelo en general es el Random Forest, ya que presenta el mejor equilibrio entre error y capacidad de generalización:

- RMSE más bajo en validación (224.60)

- Mayor R² en validación (0.868)

- Aunque su RMSE de test (348.98) no es el más bajo absoluto, su R² de test (0.786) es comparable con el DNN (0.792), y su comportamiento general es más estable.

## ¿Alguno presentó overfitting o underfitting? ¿Cómo lo detectó?

Random Forest muestra señales leves de overfitting:

- Su R² de entrenamiento es 0.9739, muy alto. Pero en validación y test baja a ~0.86 y ~0.79, lo que indica una pequeña caída, típica del sobreajuste.

- DNN tiene peor desempeño en validación (R² = 0.741) que en entrenamiento (R² = 0.869), lo que sugiere que:

- También sufre de overfitting, posiblemente más pronunciado.

- El modelo no generaliza tan bien como el Random Forest.

- kNN tiene un desempeño más parejo entre entrenamiento y validación/test, pero con valores de R² más bajos (especialmente en test: 0.737), lo cual no indica overfitting, sino que el modelo es menos expresivo o flexible (podría considerarse como leve underfitting en este contexto).

## ¿Cuál seleccionaría para producción y por qué?

Seleccionariamos el modelo Random Forest para producción por las siguientes razones:

- Mejor rendimiento global (menor error y mayor R² en validación y test).

- Balance entre capacidad predictiva y generalización.

- Robustez y facilidad de interpretación: permite obtener importancia de variables, es menos sensible al escalado y al ruido.

- Rendimiento aceptable en test, indicando que generaliza bien a datos no vistos.

---

# 5) Prueba con muestra artificial

## Datos creados

| Company   | TypeName   | Inches | Cpu                  |   Ram_GB | Memory     | Gpu             | OpSys      |   Weight_kg |   ScreenWidth |   ScreenHeight | Touchscreen |
|:----------|:-----------|:-------|:---------------------|----------:|:------------|:----------------|:-----------|-------------:|---------------:|----------------:|:-------------|
| Dell      | Gaming     |   15.6 | Intel Core i7 2.8GHz |        16 | 512GB SSD   | Nvidia GTX 1050 | Windows 10 |         2.50 |           1920 |            1080 | False        |

## Resultado

![Test](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Test.png)

## ¿El resultado tiene sentido?

Sí, el resultado es coherente con el mercado y con lo aprendido por el modelo:

- Marca Dell → está en un rango medio-alto de precios, no tan caro como Apple o Razer, pero tampoco tan barato como Acer o Lenovo de gama baja.

- Gaming + i7 + 16GB RAM + GPU dedicada (GTX 1050) + SSD → estas características empujan el precio hacia un segmento superior a los notebooks comunes (500–900 €).

- Resolución Full HD y peso de 2.5kg → son estándar en portátiles gaming de gama media.

- Precio cercano a 1400 € resulta consistente: no tan alto como un portátil premium con GPU más potente, ni tan bajo como un notebook de entrada.

## ¿Qué pasaría si modificara una o más variables de la muestra?

El modelo ajustaría la predicción en función de las características (Los ejemplos a continuación se hicieron cambiando solo la variable mencionada, no es acumulativo):

- RAM (ej. subir de 16GB → 32GB): El precio se dispara, ya que se vio una relación bastante alta entre RAM y precio.

![Test_Ram](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Test_Ram.png)

- Pantalla (ej. 1920x1080 → 3840x2160): El precio subiría de forma significativa, porque el análisis mostró fuerte correlación entre resolución y precio.

![Test_Screen](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Test_Screen.png)

- Marca (ej. Dell → Razer): El precio aumentaría considerablemente, incluso sin cambiar especificaciones técnicas, porque la marca influye en el valor medio.

![Test_Company](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Test_Company.png)

- Peso (ej. 2.5kg → 1.3kg): El impacto sería pequeño, pero los equipos más ligeros con especificaciones altas suelen ser más caros (ej. ultrabooks premium).

![Test_Weight](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/DNN/Test_Weight.png)

# 6) Validación: K-Fold y LOOCV

## K-Fold Cross-Validation

**Qué es**: se divide el dataset en **K** partes (*folds*). Se entrena **K** veces, cada vez dejando un fold para validación y usando los **K-1** restantes para entrenamiento; se **promedian métricas**.

**Ventajas**:
- Estimación más **estable** de desempeño que un solo split (*train/val/test*).
- **Mejor uso** de datos (cada muestra valida una vez y entrena K-1 veces).
- Permite **selección de hiperparámetros** sin tocar el test final (con *nested CV* si se quiere ser estricto).

**Desventajas**:
- Mayor **costo computacional** que un único split.

## Leave-One-Out CV (LOOCV)

**Qué es**: caso límite de K-Fold con **K = N** (**1303 folds** aquí). En cada iteración se entrena con **N-1** instancias y valida con **1**.

**Ventajas**:
- Máximo uso del **conjunto de entrenamiento**; mínimo **sesgo** en la estimación.

**Desventajas**:
- Muy **costoso** (entrenar ~**1303** veces).
- **Alta varianza** en la estimación de error para modelos inestables; diferencia pequeña en *sets* grandes frente a K-Fold (p. ej., **K=5** o **10**).

## ¿Aplicables al dataset?

- **Sí**. Con ~**1303** filas y mezcla de variables limpias/derivadas, **K-Fold (K=5 o 10)** es **altamente recomendable** para comparar modelos/hiperparámetros.  
- **LOOCV** es posible pero **poco práctico** por costo y **no suele mejorar** la estimación respecto a **K=10**.

## Beneficios frente a esquema tradicional (train/val/test)

- Menor **dependencia del azar** de un único split.
- **Mejor uso** del tamaño muestral **moderado** (**1303 filas**) para entrenar y validar.
- Facilita **tuning** y comparación de modelos con **métricas promedio y desviaciones** (conclusiones más robustas).

