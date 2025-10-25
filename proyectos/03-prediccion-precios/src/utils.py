# utils.py

def load_data(file_path):
    """
    Carga datos desde un archivo CSV y devuelve un DataFrame de pandas.
    
    :param file_path: Ruta del archivo CSV.
    :return: DataFrame de pandas con los datos cargados.
    """
    import pandas as pd
    return pd.read_csv(file_path)

def preprocess_data(df):
    """
    Preprocesa el DataFrame eliminando valores nulos y convirtiendo tipos de datos.
    
    :param df: DataFrame de pandas a preprocesar.
    :return: DataFrame de pandas preprocesado.
    """
    df = df.dropna()
    # Aquí se pueden agregar más pasos de preprocesamiento según sea necesario
    return df

def split_data(df, target_column):
    """
    Divide el DataFrame en características y variable objetivo.
    
    :param df: DataFrame de pandas.
    :param target_column: Nombre de la columna objetivo.
    :return: Tuple de DataFrames (X, y).
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def save_model(model, file_path):
    """
    Guarda el modelo entrenado en un archivo.
    
    :param model: Modelo entrenado.
    :param file_path: Ruta donde se guardará el modelo.
    """
    import joblib
    joblib.dump(model, file_path)

def load_model(file_path):
    """
    Carga un modelo desde un archivo.
    
    :param file_path: Ruta del archivo del modelo.
    :return: Modelo cargado.
    """
    import joblib
    return joblib.load(file_path)