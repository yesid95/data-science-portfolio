# Configuración de VS Code para Data Science Portfolio

## Configuración Completada ✅

### Archivos de Configuración Creados:

1. **`.vscode/settings.json`** - Configuración del workspace
2. **`.vscode/tasks.json`** - Tareas automatizadas
3. **`.vscode/launch.json`** - Configuración de debugging
4. **`.vscode/extensions.json`** - Extensiones recomendadas

## Configuración del Entorno Virtual

### Settings.json - Configuración Principal
```json
{
    "python.defaultInterpreterPath": "./.venv/Scripts/python.exe",
    "python.terminal.activateEnvironment": true,
    "python.terminal.activateEnvInCurrentTerminal": true
}
```

### Características Configuradas:

#### 🐍 Python
- ✅ Intérprete automático del entorno virtual
- ✅ Activación automática en terminal
- ✅ Paths de análisis configurados
- ✅ Formatting con Black
- ✅ Linting con Flake8

#### 📓 Jupyter Notebooks
- ✅ Kernel por defecto configurado
- ✅ Asociación automática de archivos .ipynb
- ✅ Toolbar de celdas configurado
- ✅ Root del workspace para notebooks

#### 🔧 Testing
- ✅ Pytest habilitado
- ✅ Unittest deshabilitado
- ✅ Args de pytest configurados

## Tareas Disponibles (Ctrl+Shift+P -> Tasks)

1. **Activar Entorno Virtual** - Activa manualmente el entorno
2. **Instalar Dependencias** - Instala desde requirements.txt
3. **Jupyter Notebook** - Lanza Jupyter Notebook
4. **Jupyter Lab** - Lanza Jupyter Lab
5. **Actualizar Requirements** - Actualiza requirements.txt

## Configuraciones de Debug

1. **Python: Archivo Actual** - Debug del archivo abierto
2. **Python: Proyecto Data Science** - Debug del proyecto completo
3. **Python: Pytest** - Debug de tests

## Extensiones Recomendadas

### Core Python
- `ms-python.python` - Python principal
- `ms-python.vscode-pylance` - Language server
- `ms-python.debugpy` - Debugger

### Jupyter
- `ms-toolsai.jupyter` - Jupyter principal
- `ms-toolsai.jupyter-keymap` - Atajos de Jupyter
- `ms-toolsai.jupyter-renderers` - Renderizadores

### Calidad de Código
- `ms-python.black-formatter` - Formatter
- `ms-python.flake8` - Linter
- `njpwerner.autodocstring` - Auto docstrings

### Utilidades
- `formulahendry.code-runner` - Ejecutar código
- `aaron-bond.better-comments` - Mejores comentarios
- `kevinrose.vsc-python-indent` - Indentación Python

## Cómo Verificar la Configuración

### 1. Verificar Intérprete
```
Ctrl+Shift+P -> "Python: Select Interpreter"
```
Debería mostrar: `./.venv/Scripts/python.exe`

### 2. Verificar Terminal
Al abrir un nuevo terminal, debería mostrar `(.venv)` al inicio.

### 3. Verificar Jupyter
Al abrir un notebook, el kernel debería ser del entorno virtual.

## Solución de Problemas

### Problema: Terminal no activa el entorno
**Solución:**
```powershell
# Manual
.\activate_env.ps1
# O directamente
.\.venv\Scripts\Activate.ps1
```

### Problema: Jupyter no encuentra las librerías
**Solución:**
1. Verificar que el kernel sea del entorno virtual
2. Reinstalar ipykernel: `pip install ipykernel`
3. Registrar kernel: `python -m ipykernel install --user --name=venv`

### Problema: VS Code no detecta el intérprete
**Solución:**
1. `Ctrl+Shift+P` -> "Python: Select Interpreter"
2. Seleccionar `./.venv/Scripts/python.exe`
3. Reiniciar VS Code si es necesario

## Atajos Útiles

| Atajo | Acción |
|-------|---------|
| `Ctrl+Shift+P` | Paleta de comandos |
| `Ctrl+Shift+~` | Nuevo terminal |
| `F5` | Iniciar debugging |
| `Ctrl+F5` | Ejecutar sin debug |
| `Shift+Enter` | Ejecutar celda de notebook |

## Estructura Final del Proyecto

```
data-science-portfolio/
├── .vscode/                 # Configuración VS Code
│   ├── settings.json       # ✅ Configuración principal
│   ├── tasks.json          # ✅ Tareas automatizadas
│   ├── launch.json         # ✅ Debug configs
│   └── extensions.json     # ✅ Extensiones recomendadas
├── .venv/                   # Entorno virtual
├── proyectos/              # Proyectos de data science
├── recursos/               # Recursos compartidos
├── .gitignore              # ✅ Archivos a ignorar
├── .python-version         # ✅ Versión de Python
├── requirements.txt        # ✅ Dependencias
├── activate_env.ps1        # ✅ Script de activación
├── ENTORNO_VIRTUAL.md      # ✅ Documentación entorno
└── README.md              # Documentación principal
```

¡Todo está listo para comenzar a desarrollar! 🚀