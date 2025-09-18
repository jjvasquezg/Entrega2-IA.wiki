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

Todas las tablas y gráficas fueron generadas anteriormente. A continuación, las **lecturas clave**:

### Distribuciones & estadísticos

- **`Price_euros`**: distribución **sesgada a la derecha** (cola larga), con mayoría entre **~500–1500 €**.  
  → Sugiere que **modelos robustos a outliers** o **transformaciones** (p. ej., **log-precio**) podrían ayudar.

- **`Inches`**: picos en **13.3”**, **14”**, **15.6”** y **17.3”**, consistente con el mercado.

- **Categóricas**:  
  - **`Company`**: dominan **Dell** y **Lenovo**, luego **HP**, **Asus**, **Acer**.  
  - **`TypeName`**: predominan **Notebook** y **Gaming/Ultrabook**.  
  - **`ScreenResolution`**: muy frecuente **Full HD 1920×1080**; hay variación a **1366×768** y resoluciones **2K/4K**.  
  - **`Ram`** (como texto): modos en **8GB**, **4GB**, **16GB** (por eso se pasó a `Ram_GB`).

> **Aporte para ML**: conocer **moda/variabilidad** permite elegir estrategias de **codificación** (one-hot/target encoding), tratamiento de **outliers** y **transformaciones**.

### Correlaciones (numéricas)

Con variables “limpias” derivadas:

- **Corr(`Price_euros`, `Ram_GB`) ≈ 0.74** → la **RAM** es un **fuerte predictor** del precio.  
- **Corr(`Price_euros`, `ScreenWidth`) ≈ 0.56** y con **`ScreenHeight` ≈ 0.55** → mayor **resolución** suele asociarse a mayor **precio**.  
- **Corr(`Price_euros`, `Weight_kg`) ≈ 0.21** → señal **débil** (equipos más pesados a veces son *workstation* más caras, pero también hay *gaming* livianos costosos).  
- `Inches` tiene relación **más débil** que la resolución; el **tamaño por sí solo** no determina el precio, la **resolución** sí.

> **Aporte para ML**: guía **selección de variables** y **feature engineering**. Por ejemplo, extraer **ancho/alto** de pantalla y *flag* **Touchscreen** tiene más sentido que usar solo `Inches`.

### Relación predictoras ↔ *target*

- **`Price_euros` vs `Ram_GB`**: clara **tendencia creciente** por escalones (8→16→32 GB).  
- **`Price_euros` vs `ScreenWidth`**: **tendencia positiva**; resoluciones **2560** y **3840** suelen tener precios altos.  
- **`Price_euros` vs `Weight_kg`**: patrón **difuso** (mezcla de segmentos).

### Medias por categoría

- **Por `Company`**: marcas como **Apple**, **Razer**, **MSI** tienden a **medias de precio más altas** que marcas de entrada.  
- **Por `TypeName`**: **Workstation** y **Gaming** con medias mayores que **Notebook**.  
- **Por `Ram_GB`**: crecimiento **monótono** del precio con la RAM.

> **Aporte para ML**: confirma que **RAM**, **resolución de pantalla** y **tipo/marca** son fuertes candidatos; sugiere **codificación categórica cuidadosa** (alta cardinalidad en `Cpu`, `Gpu`, `Product`) y **descomposición** (marca/familia/modelo/frecuencia).

### Calidad de datos / faltantes

Se generó una tabla de **valores faltantes por columna**. *(En esta versión no hay grandes huecos, pero `Memory`, `Cpu`, `Gpu` y `ScreenResolution` requieren **normalización**).*

**Recomendaciones de preprocesamiento**:
- Parsear **`Memory`** → `SSD_GB`, `HDD_GB`, `Flash_GB`, `Hybrid_GB`.  
- Parsear **`Cpu/Gpu`** → **marca**, **familia** y **frecuencia** (numérica).  
- **One-hot/Target encoding** para `Company`, `TypeName`, `OpSys`.  
- *(Opcional)* transformar **`log(Price_euros)`** para estabilizar varianza.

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

