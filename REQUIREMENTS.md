# 📦 Gestión de Dependencias - Data Science Portfolio

## Archivos de Requirements

### 📄 `requirements.txt` (Principal)
Contiene **solo las librerías principales** que necesitas instalar directamente. Este archivo es más limpio y fácil de mantener.

**Categorías incluidas:**
- 📊 **Análisis de Datos**: pandas, numpy
- 📈 **Visualización**: matplotlib, seaborn, wordcloud
- 🤖 **Machine Learning**: scikit-learn, tensorflow, keras
- 🔤 **NLP**: textblob, vaderSentiment, nltk
- 👁️ **Visión por Computadora**: opencv-python
- 📓 **Desarrollo**: jupyter, notebook, jupyterlab
- 🛠️ **Utilidades**: requests, tqdm, pillow

### 📄 `requirements-full.txt` (Completo)
Contiene **TODAS las dependencias** incluyendo las sub-dependencias instaladas automáticamente. Útil para reproducir exactamente el mismo entorno.

## 🚀 Instalación

### Opción 1: Instalación Normal (Recomendada)
```bash
pip install -r requirements.txt
```

### Opción 2: Reproducción Exacta
```bash
pip install -r requirements-full.txt
```

## 🔄 Actualización de Requirements

### Agregar nueva librería
```bash
# 1. Instalar la librería
pip install nueva-libreria

# 2. Agregar manualmente a requirements.txt (con versión)
echo "nueva-libreria==1.0.0" >> requirements.txt

# 3. Actualizar requirements completo
pip freeze > requirements-full.txt
```

### Verificar instalación
```python
# Ejecutar en Python para verificar
import pandas, numpy, sklearn, tensorflow
print("✅ Todas las librerías principales funcionan!")
```

## 📋 Librerías Instaladas (Últimas Versiones)

| Librería | Versión | Propósito |
|----------|---------|-----------|
| **pandas** | 2.3.3 | Manipulación de datos |
| **numpy** | 2.2.6 | Computación numérica |
| **matplotlib** | 3.10.7 | Gráficos básicos |
| **seaborn** | 0.13.2 | Visualización estadística |
| **scikit-learn** | 1.7.2 | Machine Learning |
| **tensorflow** | 2.20.0 | Deep Learning |
| **keras** | 3.11.3 | API de TensorFlow |
| **opencv-python** | 4.12.0.88 | Visión por computadora |
| **textblob** | 0.19.0 | Procesamiento de texto |
| **vaderSentiment** | 3.3.2 | Análisis de sentimientos |
| **nltk** | 3.9.2 | Procesamiento de lenguaje |
| **wordcloud** | 1.9.4 | Nubes de palabras |
| **jupyter** | 1.1.1 | Notebooks interactivos |
| **requests** | 2.32.5 | Cliente HTTP |
| **pillow** | 12.0.0 | Procesamiento de imágenes |
| **tqdm** | 4.67.1 | Barras de progreso |

## ⚙️ Configuración del Entorno

- **Python**: 3.13.3
- **Entorno Virtual**: `venv/`
- **SO**: Windows 11
- **Fecha de actualización**: 25 de octubre de 2025

## 📝 Notas

- El archivo `requirements-full.txt` está en `.gitignore` para evitar conflictos
- Siempre usar el entorno virtual antes de instalar nuevas librerías
- VS Code está configurado para usar automáticamente el entorno virtual
- Los warnings de TensorFlow sobre oneDNN son normales y no afectan la funcionalidad