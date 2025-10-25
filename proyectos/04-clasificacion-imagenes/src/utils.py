# utils.py

def load_image(image_path):
    """Carga una imagen desde el sistema de archivos."""
    from PIL import Image
    return Image.open(image_path)

def preprocess_image(image, target_size=(224, 224)):
    """Preprocesa la imagen para la clasificación."""
    image = image.resize(target_size)
    image = np.array(image) / 255.0  # Normaliza la imagen
    return image

def display_image(image):
    """Muestra una imagen utilizando matplotlib."""
    import matplotlib.pyplot as plt
    plt.imshow(image)
    plt.axis('off')
    plt.show()

def save_model(model, model_path):
    """Guarda el modelo entrenado en el sistema de archivos."""
    import joblib
    joblib.dump(model, model_path)

def load_model(model_path):
    """Carga un modelo previamente guardado."""
    import joblib
    return joblib.load(model_path)