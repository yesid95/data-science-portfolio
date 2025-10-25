# utils.py

def load_data(file_path):
    """
    Carga un archivo de datos desde la ruta especificada.
    
    Args:
        file_path (str): Ruta del archivo a cargar.
        
    Returns:
        DataFrame: Un DataFrame de pandas con los datos cargados.
    """
    import pandas as pd
    return pd.read_csv(file_path)

def summarize_data(df):
    """
    Devuelve un resumen básico del DataFrame.
    
    Args:
        df (DataFrame): DataFrame a resumir.
        
    Returns:
        dict: Un diccionario con estadísticas descriptivas y la forma del DataFrame.
    """
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'description': df.describe(include='all')
    }
    return summary

def plot_distribution(df, column):
    """
    Plotea la distribución de una columna específica del DataFrame.
    
    Args:
        df (DataFrame): DataFrame que contiene la columna.
        column (str): Nombre de la columna a plotear.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(10, 6))
    sns.histplot(df[column], bins=30, kde=True)
    plt.title(f'Distribución de {column}')
    plt.xlabel(column)
    plt.ylabel('Frecuencia')
    plt.show()