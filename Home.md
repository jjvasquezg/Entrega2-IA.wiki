# Informe Técnico: Análisis de Dataset de Precios de Laptops

> **Nota**: Se han aplicado ajustes de formato y redacción para mayor claridad, **sin alterar la información importante** (métricas, cifras, correlaciones, conclusiones clave).

---

## 1) Análisis preliminar del problema

### a) Tipo de problema y *target*

- **Target (variable objetivo)**: `Price_euros` (detectada como la última columna y con semántica clara de “precio”).
- **Tipo de problema**: **Regresión**.
- **Justificación**: `Price_euros` es **numérica continua** con **791 valores distintos** en **1303 filas**; no corresponde a clases discretas sino a un valor monetario a predecir.

### b) Tipos de variables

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

### c) Protocolo de adquisición / generación de datos

Este dataset pertenece a la familia de **“Laptop Price”** usados con frecuencia en Kaggle/Repos, con columnas como `Company`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight`, `Price_euros`.  
En estas referencias públicas se indica que **proviene de listados de productos de e-commerce** (entradas de catálogo) y que existen versiones “uncleaned/cleaned”: conjuntos **raspados** de una tienda online y luego **limpiados/procesados por la comunidad** (tipos, unidades, combinación de memorias, etc.).

- **Referencias**  
  - GitHub · *múltiples repos* (+2)  
  - Kaggle · *conjuntos similares* (+2)

---

## 2) EDA (Exploratory Data Analysis)

El análisis exploratorio de datos (EDA) fue realizado sobre el dataset proporcionado. A continuación se presentan los hallazgos clave, acompañados por las figuras generadas.

### Distribuciones y Estadísticos Descriptivos

![Distribuciones numéricas](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_1.png)

- **Inches**: picos en 13.3", 14", 15.6" y 17.3", consistente con la oferta comercial.
- **Ram_GB**: predominancia de 8GB, 4GB y 16GB.
- **Weight_kg**: concentración en torno a 1.3–2.6 kg, con algunos outliers.
- **ScreenWidth**: picos en 1366px y 1920px.
- **ScreenHeigth**: picos en 768px y 1080px.
- **Price_euros**: distribución sesgada a la izquierda, concentrada entre 200–2000€ con algunos valores por fuera del umbral.

### Distribución de Variables Categóricas

![Distribución Company](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_2.png)

- **Company**: dominan Dell y Lenovo, seguidos por HP, Asus y Acer.

![Distribución TypeName](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_3.png)

- **TypeName**: predominan Notebook, Gaming y Ultrabook.

![Distribución OpSys](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_4.png)

- **OpSys**: Windows 10 domina, seguido por No OS y MacOS.

Estas variables categóricas son clave para codificación (one-hot, target encoding) en tareas de ML.

### Correlaciones entre Variables Numéricas

![Matriz de correlación](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_5.png)

- **RAM (0.74)** y **resolución (ScreenWidth 0.56, ScreenHeight 0.55)** tienen alta correlación con el precio.
- **Weight_kg (0.21)** y **Inches (0.23)** tienen correlaciones débiles, indicando una relación menos directa.

Implicación: Variables como RAM y resolución son buenos candidatos para modelos predictivos.

### Relación entre Predictoras y Precio (Target)

![Precio vs RAM](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_6.png)

- Tendencia escalonada: mayor RAM → mayor precio.

![Precio vs ScreenWidth](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_7.png)

- Resoluciones mayores (2560, 2880, 3840) están asociadas a precios elevados.

![Precio vs Peso](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_8.png)

- Relación poco clara; modelos costosos existen tanto en segmentos livianos como pesados.

### Promedios y resumen estadístico

![Promedio por marcas](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_9.png)

- **Apple, Razer, MSI** presentan los precios medios más altos.
- **Acer, Lenovo, HP** tienen precios más bajos en promedio.

Esto respalda que la **marca** es un fuerte diferenciador en el precio.

![Resumen Estadístico](https://github.com/jjvasquezg/Entrega2-IA/blob/main/Media/EDA/Figure_10.png)

- Variables estádisticas generadas por el script.

### Calidad de Datos y Preprocesamiento

- No se encontraron **valores faltantes**.
- Columnas como **Memory, Cpu, Gpu, ScreenResolution** requieren normalización y parseo.

Este análisis establece las bases para una modelización efectiva y guía decisiones de limpieza, transformación y selección de variables.

---

## 6) Validación: K-Fold y LOOCV

### K-Fold Cross-Validation

**Qué es**: se divide el dataset en **K** partes (*folds*). Se entrena **K** veces, cada vez dejando un fold para validación y usando los **K-1** restantes para entrenamiento; se **promedian métricas**.

**Ventajas**:
- Estimación más **estable** de desempeño que un solo split (*train/val/test*).
- **Mejor uso** de datos (cada muestra valida una vez y entrena K-1 veces).
- Permite **selección de hiperparámetros** sin tocar el test final (con *nested CV* si se quiere ser estricto).

**Desventajas**:
- Mayor **costo computacional** que un único split.

### Leave-One-Out CV (LOOCV)

**Qué es**: caso límite de K-Fold con **K = N** (**1303 folds** aquí). En cada iteración se entrena con **N-1** instancias y valida con **1**.

**Ventajas**:
- Máximo uso del **conjunto de entrenamiento**; mínimo **sesgo** en la estimación.

**Desventajas**:
- Muy **costoso** (entrenar ~**1303** veces).
- **Alta varianza** en la estimación de error para modelos inestables; diferencia pequeña en *sets* grandes frente a K-Fold (p. ej., **K=5** o **10**).

### ¿Aplicables al dataset?

- **Sí**. Con ~**1303** filas y mezcla de variables limpias/derivadas, **K-Fold (K=5 o 10)** es **altamente recomendable** para comparar modelos/hiperparámetros.  
- **LOOCV** es posible pero **poco práctico** por costo y **no suele mejorar** la estimación respecto a **K=10**.

### Beneficios frente a esquema tradicional (train/val/test)

- Menor **dependencia del azar** de un único split.
- **Mejor uso** del tamaño muestral **moderado** (**1303 filas**) para entrenar y validar.
- Facilita **tuning** y comparación de modelos con **métricas promedio y desviaciones** (conclusiones más robustas).

> Aun así, conviene **reservar un *test hold-out* final** (p. ej., **15–20%**) **no tocado** durante el *tuning* para reportar el rendimiento **fuera de muestra**.

---

### Checklist rápido (opcional)

- [ ] Crear variables derivadas: `Ram_GB`, `Weight_kg`, `ScreenWidth`, `ScreenHeight`, `Touchscreen`.  
- [ ] Parsear `Memory` a `SSD_GB`, `HDD_GB`, `Flash_GB`, `Hybrid_GB`.  
- [ ] Descomponer `Cpu`/`Gpu` (marca, familia, frecuencia).  
- [ ] Tratar `Company`, `TypeName`, `OpSys` (one-hot/target).  
- [ ] Evaluar **log(Price_euros)**.  
- [ ] Validar con **K-Fold (5 o 10)** y reservar **test hold-out (15–20%)**.

