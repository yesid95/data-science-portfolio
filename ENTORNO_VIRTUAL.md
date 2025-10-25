# Entorno Virtual - Data Science Portfolio

## Configuración Completada

✅ **Entorno virtual creado**: `venv/`
✅ **Python version**: 3.13.3
✅ **Dependencias instaladas**: Todas las librerías del requirements.txt

## Librerías Instaladas

### Análisis de Datos
- **pandas** (2.3.3) - Manipulación de datos
- **numpy** (2.2.6) - Computación numérica

### Visualización
- **matplotlib** (3.10.7) - Gráficos básicos
- **seaborn** (0.13.2) - Gráficos estadísticos
- **wordcloud** (1.9.4) - Nubes de palabras

### Machine Learning
- **scikit-learn** (1.7.2) - ML tradicional
- **tensorflow** (2.20.0) - Deep Learning
- **keras** (3.11.3) - API de alto nivel para TF

### Procesamiento de Texto
- **textblob** (0.19.0) - NLP básico
- **vaderSentiment** (3.3.2) - Análisis de sentimientos

### Visión por Computadora
- **opencv-python** (4.12.0.88) - Procesamiento de imágenes

### Desarrollo
- **jupyter** (1.1.1) - Jupyter Lab/Notebook
- **notebook** (7.4.7) - Jupyter Notebook

## Cómo usar el entorno virtual

### Activar el entorno
```powershell
# Opción 1: Script personalizado
.\activate_env.ps1

# Opción 2: Comando directo
.\venv\Scripts\Activate.ps1
```

### Desactivar el entorno
```powershell
deactivate
```

### Verificar instalación
```powershell
python -c "import pandas, numpy, sklearn, tensorflow; print('Todo OK!')"
```

### Instalar nuevas dependencias
```powershell
pip install nueva-libreria
pip freeze > requirements-full.txt  # Actualizar requirements completo

# Actualizar requirements.txt principal (solo librerías principales)
# Editar manualmente requirements.txt con las nuevas librerías principales
```

### Archivos de Requirements

- **`requirements.txt`**: Contiene solo las librerías principales con versiones específicas
- **`requirements-full.txt`**: Contiene TODAS las dependencias (incluidas sub-dependencias)

Para instalar desde cero:
```powershell
pip install -r requirements.txt        # Instalación normal
pip install -r requirements-full.txt   # Reproducción exacta del entorno
```

## Notas Importantes

- El directorio `venv/` está en `.gitignore` y NO se sube a Git
- Siempre activa el entorno antes de trabajar en el proyecto
- VS Code debería detectar automáticamente el entorno virtual
- Para Jupyter notebooks, selecciona el kernel del entorno virtual

## Estructura del Proyecto

```
data-science-portfolio/
├── venv/                    # Entorno virtual (no en Git)
├── proyectos/              # Proyectos individuales
├── recursos/               # Recursos compartidos
├── requirements.txt        # Dependencias del proyecto
├── environment.yml         # Configuración conda (opcional)
├── activate_env.ps1        # Script de activación
└── README.md              # Documentación principal
```