"""
Módulo de utilidades para análisis de sentimientos en español.

Este módulo contiene funciones optimizadas para el preprocesamiento de texto,
análisis de sentimientos y detección de elementos de redes sociales,
específicamente diseñadas para datasets en español.

Autor: Osmar Yesid Rincon Zorro
Fecha: 2025-10-25
Proyecto: Análisis de Sentimientos en Tweets en Español
"""

import re
import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
from collections import Counter

# =============================================================================
# 🧹 FUNCIONES DE LIMPIEZA DE TEXTO
# =============================================================================


def clean_text(text):
    """
    Limpia el texto eliminando caracteres no deseados y
    convirtiéndolo a minúsculas.
    
    Args:
        text (str): Texto a limpiar.
    
    Returns:
        str: Texto limpio.
    """
    # Eliminar URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Eliminar menciones y hashtags
    text = re.sub(r'\@\w+|\#', '', text)
    # Eliminar caracteres no alfabéticos
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.lower().strip()


def preprocess_for_sentiment(text):
    """
    Pipeline optimizado basado en el análisis de elementos sociales.
    Diseñado específicamente para datasets de sentimientos en español.
    
    Args:
        text (str): Texto original a procesar
        
    Returns:
        str: Texto procesado optimizado para análisis de sentimientos
    """
    if pd.isna(text):
        return ""
    
    text = str(text)
    
    # 1. CONSERVAR EMOJIS (convertir a texto descriptivo)
    text = convert_emojis_to_text(text)
    
    # 2. ELIMINAR MENCIONES (reducir sesgo)
    text = re.sub(r'@\w+', '', text)
    
    # 3. ELIMINAR URLs (ruido)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # 4. CONSERVAR INTENSIDAD EMOCIONAL
    text = normalize_punctuation_intensity(text)
    
    # 5. PROCESAR HASHTAGS CONTEXTUALMENTE
    text = process_hashtags_contextually(text)
    
    # 6. LIMPIEZA FINAL
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def convert_emojis_to_text(text):
    """
    Convierte emojis comunes a su descripción textual en español.
    
    Args:
        text (str): Texto con emojis
        
    Returns:
        str: Texto con emojis convertidos a descripción
    """
    emoji_dict = {
        # Emociones positivas
    '😀': 'cara muy feliz',
    '😃': 'cara feliz con ojos sonrientes',
    '😄': 'cara feliz con ojos cerrados',
    '😁': 'cara radiante con ojos sonrientes',
    '😆': 'cara feliz entrecerrada',
    '😅': 'cara feliz con sudor',
    '🤣': 'cara llorando de risa',
    '😂': 'cara con lagrimas de alegria',
    '🙂': 'cara ligeramente sonriente',
    '🙃': 'cara al reves',
    '😉': 'cara guiñando',
    '😊': 'cara sonriente con ojos sonrientes',
    '😇': 'cara sonriente con aureola',
    '🥰': 'cara sonriente con corazones',
    '😍': 'cara sonriente con ojos de corazon',
    '🤩': 'cara con ojos de estrella',
    '😘': 'cara lanzando beso',
    '😗': 'cara besando',
    '☺️': 'cara sonriente',
    '😚': 'cara besando con ojos cerrados',
    '😙': 'cara besando con ojos sonrientes',
    '🥲': 'cara sonriente con lagrima',
    
    # Emociones negativas
    '😔': 'cara pensativa',
    '😞': 'cara decepcionada',
    '😟': 'cara preocupada',
    '😣': 'cara perseverante',
    '😖': 'cara confundida',
    '😫': 'cara cansada',
    '😩': 'cara llorosa',
    '🥺': 'cara suplicante',
    '😢': 'cara llorando',
    '😭': 'cara llorando fuerte',
    '😤': 'cara con vapor por nariz',
    '😠': 'cara enojada',
    '😡': 'cara muy enojada',
    '🤬': 'cara con simbolos en boca',
    '🤯': 'cabeza explotando',
    '😳': 'cara sonrojada',
    '🥵': 'cara con calor',
    '🥶': 'cara con frio',
    '😱': 'cara gritando de miedo',
    '😨': 'cara asustada',
    '😰': 'cara ansiosa con sudor',
    '😥': 'cara triste pero aliviada',
    
    # Emociones neutras/otras
    '😐': 'cara neutral',
    '😑': 'cara sin expresion',
    '😶': 'cara sin boca',
    '🙄': 'cara con ojos en blanco',
    '😏': 'cara con sonrisa de lado',
    '😣': 'cara perseverante',
    '😥': 'cara triste pero aliviada',
    '😮': 'cara con boca abierta',
    '🤐': 'cara con boca cerrada',
    '😯': 'cara muda',
    '😪': 'cara somnolienta',
    '😴': 'cara durmiendo',
    '🤤': 'cara babeando',
    '😷': 'cara con mascarilla medica',
    '🤒': 'cara con termometro',
    '🤕': 'cara con vendaje',
    '🤢': 'cara nauseabunda',
    '🤮': 'cara vomitando',
    '🤧': 'cara estornudando',
    '🥴': 'cara mareada',
    '😵': 'cara aturdida',
    '🤠': 'cara vaquera',
    
    # Corazones y amor
    '❤️': 'corazon rojo',
    '🧡': 'corazon naranja',
    '💛': 'corazon amarillo',
    '💚': 'corazon verde',
    '💙': 'corazon azul',
    '💜': 'corazon morado',
    '🖤': 'corazon negro',
    '🤍': 'corazon blanco',
    '🤎': 'corazon marron',
    '💔': 'corazon roto',
    '❣️': 'corazon exclamacion',
    '💕': 'dos corazones',
    '💞': 'corazones giratorios',
    '💓': 'corazon latiendo',
    '💗': 'corazon creciendo',
    '💖': 'corazon brillante',
    '💘': 'corazon con flecha',
    '💝': 'corazon con lazo',
    
    # Gestos y manos
    '👍': 'pulgar arriba',
    '👎': 'pulgar abajo',
    '👌': 'gesto perfecto',
    '✌️': 'signo victoria',
    '🤞': 'dedos cruzados',
    '🤟': 'gesto te amo',
    '🤘': 'gesto rock',
    '🤙': 'llamame gesto',
    '👈': 'dedo apuntando izquierda',
    '👉': 'dedo apuntando derecha',
    '👆': 'dedo apuntando arriba',
    '👇': 'dedo apuntando abajo',
    '☝️': 'dedo indice arriba',
    '✋': 'mano levantada',
    '🤚': 'dorso mano levantada',
    '🖐️': 'mano con dedos separados',
    '🖖': 'saludo vulcano',
    '👋': 'mano saludando',
    '🤝': 'apretón manos',
    '👏': 'manos aplaudiendo',
    '🙌': 'manos levantadas celebrando',
    '👐': 'manos abiertas',
    '🤲': 'palmas hacia arriba',
    '🙏': 'manos unidas',
    
    # Caras con accesorios
    '🕶️': 'lentes de sol',
    '🤓': 'cara nerd',
    '🧐': 'cara con monoculo',
    
    # Símbolos comunes
    '✨': 'brillos',
    '💫': 'estrella mareada',
    '⭐': 'estrella',
    '🌟': 'estrella brillante',
    '💥': 'explosion',
    '💢': 'simbolo enojo',
    '💨': 'nube corriendo',
    '💤': 'simbolo durmiendo',
    '💯': 'cien puntos',
    '🔥': 'fuego',
    '💧': 'gota agua',
    '💦': 'gotas sudor',
    
    # Objetos expresivos
    '🎉': 'gorro fiesta',
    '🎊': 'confeti',
    '🎈': 'globo',
    '🎁': 'regalo',
    '🌹': 'rosa',
    '🌺': 'hibisco',
    '🌻': 'girasol',
    '🌷': 'tulipan',
    '💐': 'ramo flores',
    
    # Comida emocional
    '🍰': 'pastel',
    '🎂': 'torta cumpleanos',
    '🍻': 'cervezas brindando',
    '🥂': 'copas brindando',
    '🍷': 'copa vino',
    '☕': 'cafe',
    '🫖': 'tetera',
    '🍕': 'pizza',
    '🍔': 'hamburguesa',
    '🍟': 'papas fritas',
    '🍿': 'palomitas',
    '🍭': 'paleta',
    '🍬': 'dulce',
    '🍫': 'chocolate',
    '🧁': 'cupcake'
    }
    
    for emoji, text_desc in emoji_dict.items():
        text = text.replace(emoji, text_desc)
    
    return text


# =============================================================================
# 🧩 FUNCIONES ADICIONALES PARA EMOJIS Y ELEMENTOS SOCIALES (UTILIDADES)
# =============================================================================


def analyze_emoji_distribution(text_series):
    """
    Analiza la distribución de emojis en una Serie de texto.

    Args:
        text_series (pd.Series): Serie con textos originales

    Returns:
        dict: Estadísticas (texts_with_emojis, emoji_percentage, total_emojis,
              avg_emojis_per_text, unique_emojis, top_emojis)
    """
    # Contar emojis por fila
    emoji_lists = text_series.fillna('').apply(detect_emojis)
    emoji_counts = emoji_lists.apply(len)

    total_texts = len(text_series)
    texts_with_emojis = (emoji_counts > 0).sum()
    total_emojis = emoji_counts.sum()
    avg_emojis = emoji_counts.mean()

    # Contar emojis únicos y top
    all_emojis = [e for sub in emoji_lists for e in sub]
    unique_emojis = len(set(all_emojis))
    from collections import Counter
    top_emojis = [x for x, _ in Counter(all_emojis).most_common(10)]

    return {
        'texts_with_emojis': int(texts_with_emojis),
        'emoji_percentage': (texts_with_emojis / total_texts * 100) if total_texts else 0,
        'total_emojis': int(total_emojis),
        'avg_emojis_per_text': float(avg_emojis),
        'unique_emojis': int(unique_emojis),
        'top_emojis': top_emojis
    }


def convert_emojis_to_spanish_text(text):
    """
    Wrapper - convierte emojis a descripciones en español usando
    la función existente `convert_emojis_to_text`.
    """
    return convert_emojis_to_text(text)


def analyze_emoji_conversion_effectiveness(before_series, after_series):
    """
    Compara series antes/después para estimar cuántos emojis fueron
    convertidos y cuántos textos cambiaron.

    Args:
        before_series (pd.Series): Texto original (con emojis)
        after_series (pd.Series): Texto tras la conversión

    Returns:
        dict: emojis_converted, texts_modified, conversion_rate
    """
    before_lists = before_series.fillna('').apply(detect_emojis)
    emojis_found = before_lists.apply(len).sum()

    texts_modified = (before_series.fillna('') != after_series.fillna('')).sum()

    conversion_rate = (texts_modified / len(before_series) * 100) if len(before_series) else 0

    return {
        'emojis_converted': int(emojis_found),
        'texts_modified': int(texts_modified),
        'conversion_rate': float(conversion_rate)
    }


def extract_emotional_intensity_features(text_series):
    """
    Extrae features de intensidad emocional desde textos ya procesados
    (por ejemplo, después de convertir emojis y tokenizar risas/énfasis).

    Args:
        text_series (pd.Series): Serie con textos procesados

    Returns:
        dict: Diccionario con listas/Series para cada feature
    """
    # Patrones
    risa_pattern = re.compile(r'\[RISA_[^\]]+\]|\bj{2,}a+\b|\blol+\b', flags=re.IGNORECASE)
    exclam_pattern = re.compile(r'\[EXCLAMACION_[^\]]+\]|!{2,}', flags=re.IGNORECASE)
    enfasis_pattern = re.compile(r'\[ENFASIS_[^\]]+\]|\b\w*([aeiou])\1{2,}\w*\b', flags=re.IGNORECASE)

    # Palabras indicativas de emojis (heurística sobre descripciones)
    emoji_keywords = re.compile(r'\b(cara|corazon|pulgar|mano|estrella|fuego|gorro|confeti|brillo|festejo|regalo)\w*\b', flags=re.IGNORECASE)

    emoji_count = text_series.fillna('').apply(lambda t: len(re.findall(emoji_keywords, str(t))))
    risa_count = text_series.fillna('').apply(lambda t: len(risa_pattern.findall(str(t))))
    exclam_count = text_series.fillna('').apply(lambda t: len(exclam_pattern.findall(str(t))))
    enfasis_count = text_series.fillna('').apply(lambda t: len(enfasis_pattern.findall(str(t))))

    features = {
        'emoji_count_processed': emoji_count.astype(int),
        'risa_count': risa_count.astype(int),
        'exclamacion_count': exclam_count.astype(int),
        'enfasis_count': enfasis_count.astype(int)
    }

    return features


def create_advanced_social_features(text_series, length_series=None, words_series=None):
    """
    Crea features sociales avanzadas combinando conteos de elementos expresivos
    y métricas relativas.

    Args:
        text_series (pd.Series): Textos procesados
        length_series (pd.Series): Longitud del texto (opcional)
        words_series (pd.Series): Conteo de palabras (opcional)

    Returns:
        dict: features como Series alineadas con text_series
    """
    feats = extract_emotional_intensity_features(text_series)

    df_feats = pd.DataFrame(feats)

    # expresividad_total
    df_feats['expresividad_total'] = df_feats[['emoji_count_processed', 'risa_count', 'exclamacion_count', 'enfasis_count']].sum(axis=1)

    # ratios
    if words_series is not None:
        df_feats['expresividad_ratio'] = df_feats['expresividad_total'] / (words_series.fillna(0) + 1)
    elif length_series is not None:
        # aproximar por longitud
        df_feats['expresividad_ratio'] = df_feats['expresividad_total'] / (length_series.fillna(0) + 1)
    else:
        df_feats['expresividad_ratio'] = df_feats['expresividad_total'] / 1

    # elementos sociales totales heurístico: si hay emoji/risa/exclamacion o token [MENCION]
    df_feats['has_mention'] = text_series.fillna('').str.contains(r'\[MENCION\]|@\w+', regex=True)
    df_feats['has_hashtag'] = text_series.fillna('').str.contains(r'#\w+', regex=True)
    df_feats['has_emoji_flag'] = df_feats['emoji_count_processed'] > 0

    df_feats['elementos_sociales_totales'] = (df_feats['has_mention'].astype(int) + df_feats['has_hashtag'].astype(int) + df_feats['has_emoji_flag'].astype(int))

    # Convertir a dict de Series
    result = {col: df_feats[col] for col in df_feats.columns}
    return result


def visualize_emoji_conversion_results(before_series, after_series, sentiment_series=None, feature_df=None):
    """
    Genera visualizaciones simples que comparan antes/después de la conversión
    de emojis y devuelve la figura matplotlib.
    """
    # Preparar conteos
    before_counts = before_series.fillna('').apply(lambda t: len(detect_emojis(t)))
    # para after, contar palabras descriptivas (heurística)
    after_counts = after_series.fillna('').apply(lambda t: len(re.findall(r'\b(cara|corazon|pulgar|estrella|fuego)\b', str(t), flags=re.IGNORECASE)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(before_counts, bins=range(0, max(before_counts.max(), 5) + 2), color='skyblue')
    axes[0].set_title('Distribución de emojis (antes)')
    axes[0].set_xlabel('Emojis por texto')
    axes[0].set_ylabel('Número de textos')

    axes[1].hist(after_counts, bins=range(0, max(after_counts.max(), 5) + 2), color='salmon')
    axes[1].set_title('Indicadores de emojis (descriptivos) (después)')
    axes[1].set_xlabel('Tokens descriptivos por texto')

    plt.tight_layout()
    return fig


def get_emoji_conversion_examples(before_series, after_series, n_examples=5):
    """
    Devuelve ejemplos (antes/después) con detección de cambios y emojis encontrados.
    """
    examples = []
    for before, after in zip(before_series.fillna(''), after_series.fillna('')):
        if before != after:
            examples.append({
                'original': before,
                'converted': after,
                'changes_detected': True,
                'emojis_found': detect_emojis(before)
            })
        if len(examples) >= n_examples:
            break
    return examples


def analyze_text_length_impact(before_series, after_series):
    """
    Analiza el impacto en la longitud del texto tras las conversiones.
    """
    before_lengths = before_series.fillna('').str.len()
    after_lengths = after_series.fillna('').str.len()

    avg_before = float(before_lengths.mean())
    avg_after = float(after_lengths.mean())
    avg_increase = avg_after - avg_before
    percentage_increase = (avg_increase / avg_before * 100) if avg_before else 0

    return {
        'avg_length_before': avg_before,
        'avg_length_after': avg_after,
        'avg_increase': avg_increase,
        'percentage_increase': percentage_increase
    }


# Función para detectar emojis usando rangos Unicode
def detect_emojis(text):
    """Detecta emojis en el texto usando rangos Unicode"""
    if pd.isna(text):
        return []
    
    emoji_pattern = re.compile("["
                               "\U0001F600-\U0001F64F"  # emoticons
                               "\U0001F300-\U0001F5FF"  # symbols & pictographs
                               "\U0001F680-\U0001F6FF"  # transport & map symbols
                               "\U0001F1E0-\U0001F1FF"  # flags (iOS)
                               "\U00002702-\U000027B0"
                               "\U000024C2-\U0001F251"
                               "\U0001F900-\U0001F9FF"  # supplemental symbols
                               "\U0001FA70-\U0001FAFF"  # extended symbols
                               "]+", flags=re.UNICODE)
    
    return emoji_pattern.findall(text)

def normalize_punctuation_intensity(text):
    """
    Normaliza la intensidad de la puntuación para conservar
    información emocional.
    
    Args:
        text (str): Texto con puntuación
        
    Returns:
        str: Texto con intensidad normalizada
    """
    # Múltiples signos de exclamación
    text = re.sub(r'!{3,}', ' INTENSIDAD_ALTA ', text)
    text = re.sub(r'!{2}', ' INTENSIDAD_MEDIA ', text)
    
    # Múltiples signos de interrogación
    text = re.sub(r'\?{3,}', ' PREGUNTA_INTENSA ', text)
    text = re.sub(r'\?{2}', ' PREGUNTA_ENFATICA ', text)
    
    # Múltiples puntos
    text = re.sub(r'\.{3,}', ' PAUSA_LARGA ', text)
    
    # Mayúsculas sostenidas (gritos)
    text = re.sub(r'\b[A-Z]{3,}\b',
                  lambda m: f' GRITO_{m.group().lower()} ', text)
    
    return text


def process_hashtags_contextually(text):
    """
    Procesa hashtags extrayendo contexto útil y eliminando ruido.
    
    Args:
        text (str): Texto con hashtags
        
    Returns:
        str: Texto con hashtags procesados
    """
    # Hashtags que aportan contexto emocional se convierten a texto
    emotional_hashtags = {
        '#feliz': ' feliz ',
        '#happy': ' feliz ',
        '#triste': ' triste ',
        '#sad': ' triste ',
        '#amor': ' amor ',
        '#love': ' amor ',
        '#odio': ' odio ',
        '#hate': ' odio ',
        '#enojado': ' enojado ',
        '#angry': ' enojado ',
        '#sorprendido': ' sorprendido ',
        '#surprised': ' sorprendido ',
        '#gracias': ' gracias ',
        '#thanks': ' gracias '
    }
    
    for hashtag, replacement in emotional_hashtags.items():
        text = re.sub(re.escape(hashtag), replacement, text,
                      flags=re.IGNORECASE)
    
    # Eliminar hashtags restantes que no aportan contexto emocional
    text = re.sub(r'#\w+', '', text)
    
    return text


def clean_text_for_wordcloud(text):
    """
    Limpieza básica del texto específicamente para generar wordclouds.
    
    Args:
        text (str): Texto a limpiar
        
    Returns:
        str: Texto limpio para wordcloud
    """
    if pd.isna(text):
        return ""
    
    # Convertir a string y minúsculas
    text = str(text).lower()
    
    # Remover URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remover menciones y hashtags para el análisis general
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Remover puntuación excesiva pero mantener algunas para contexto
    text = re.sub(r'[^\w\s\náéíóúñ]', ' ', text)
    
    # Remover espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# =============================================================================
# 🔍 FUNCIONES DE ANÁLISIS DE SENTIMIENTOS
# =============================================================================

# Instanciar los analizadores una vez a nivel de módulo para reutilizarlos
VADER_ANALYZER = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    """
    Analiza el sentimiento del texto utilizando TextBlob y VADER.
    
    Args:
        text (str): Texto a analizar.
    
    Returns:
        dict: Resultados del análisis de sentimiento.
    """
    # Análisis con TextBlob
    blob = TextBlob(text)
    textblob_sentiment = blob.sentiment
    
    # Análisis con VADER (reutilizando la instancia)
    vader_sentiment = VADER_ANALYZER.polarity_scores(text)
    
    return {
        'textblob': {
            'polarity': textblob_sentiment.polarity,
            'subjectivity': textblob_sentiment.subjectivity
        },
        'vader': vader_sentiment
    }


def analyze_sentiment_batch(texts):
    """
    Analiza sentimientos para una lista de textos de forma eficiente.
    
    Args:
        texts (list): Lista de textos a analizar
        
    Returns:
        list: Lista de diccionarios con resultados de análisis
    """
    results = []
    
    for text in texts:
        if pd.isna(text):
            results.append({
                'textblob': {'polarity': 0, 'subjectivity': 0},
                'vader': {'compound': 0, 'pos': 0, 'neu': 1, 'neg': 0}
            })
        else:
            # TextBlob
            blob = TextBlob(str(text))
            textblob_result = {
                'polarity': blob.sentiment.polarity,
                'subjectivity': blob.sentiment.subjectivity
            }
            
            # VADER
            vader_result = VADER_ANALYZER.polarity_scores(str(text))
            
            results.append({
                'textblob': textblob_result,
                'vader': vader_result
            })
    
    return results

# =============================================================================
# 🏷️ FUNCIONES DE DETECCIÓN DE ELEMENTOS SOCIALES
# =============================================================================


def detect_social_elements(text):
    """
    Detecta elementos de redes sociales en el texto.
    
    Args:
        text (str): Texto a analizar
        
    Returns:
        dict: Diccionario con flags de elementos detectados
    """
    if pd.isna(text):
        return {
            'has_emoji': False,
            'has_mention': False,
            'has_hashtag': False,
            'has_url': False
        }
    
    text_str = str(text)
    
    # Detectar emojis usando patrones Unicode
    emoji_pattern = re.compile("["
                               "\U0001F600-\U0001F64F"  # emoticons
                               "\U0001F300-\U0001F5FF"  # symbols & pictographs
                               "\U0001F680-\U0001F6FF"  # transport & map
                               "\U0001F1E0-\U0001F1FF"  # flags (iOS)
                               "\U00002702-\U000027B0"
                               "\U000024C2-\U0001F251"
                               "]+", flags=re.UNICODE)
    
    return {
        'has_emoji': bool(emoji_pattern.search(text_str)),
        'has_mention': '@' in text_str,
        'has_hashtag': '#' in text_str,
        'has_url': bool(re.search(r'http\S+|www\S+', text_str))
    }

# =============================================================================
# 📊 FUNCIONES DE VISUALIZACIÓN
# =============================================================================


def visualize_sentiment(sentiment_results):
    """
    Visualiza los resultados del análisis de sentimiento.
    
    Args:
        sentiment_results (dict): Resultados del análisis de sentimiento.
    """
    labels = list(sentiment_results.keys())
    values = [result['compound'] for result in sentiment_results.values()]
    
    plt.bar(labels, values, color=['blue', 'orange'])
    plt.title('Resultados del Análisis de Sentimiento')
    plt.ylabel('Puntuación de Sentimiento')
    plt.show()

# =============================================================================
# 🔧 FUNCIONES DE UTILIDAD GENERAL
# =============================================================================


def get_text_stats(text):
    """
    Obtiene estadísticas básicas del texto.
    
    Args:
        text (str): Texto a analizar
        
    Returns:
        dict: Diccionario con estadísticas del texto
    """
    if pd.isna(text):
        return {
            'length': 0,
            'word_count': 0,
            'sentence_count': 0,
            'avg_word_length': 0
        }
    
    text_str = str(text)
    words = text_str.split()
    sentences = text_str.split('.')
    
    return {
        'length': len(text_str),
        'word_count': len(words),
        'sentence_count': len([s for s in sentences if s.strip()]),
        'avg_word_length': (sum(len(word) for word in words) / len(words)
                            if words else 0)
    }


def load_spanish_stopwords():
    """
    Carga una lista completa de stopwords en español.
    
    Returns:
        set: Conjunto de stopwords en español
    """
    spanish_stopwords = {
        'de', 'la', 'que', 'el', 'en', 'y', 'a', 'es', 'se', 'no', 'te', 'lo',
        'le', 'da', 'su', 'por', 'son', 'con', 'para', 'una', 'del', 'las',
        'al', 'un', 'me', 'mi', 'tu', 'si', 'yo', 'ya', 'he', 'ha', 'mas',
        'muy', 'o', 'pero', 'como', 'todo', 'esta', 'ese', 'tan', 'fue',
        'ser', 'han', 'his', 'que', 'rt', 'https', 'co', 'www', 't', 'este',
        'esta', 'estos', 'estas', 'aquel', 'aquella', 'aquellos', 'aquellas',
        'cuando', 'donde', 'quien', 'quienes', 'como', 'porque', 'desde',
        'hasta', 'durante', 'mientras', 'sin', 'sobre', 'entre', 'contra',
        'hacia', 'ante', 'bajo', 'tras'
    }
    return spanish_stopwords


def analyze_word_frequency_distribution(text_series, min_length=2, max_words=None, remove_stopwords=True):
    """
    Analiza la distribución de frecuencia de palabras en una serie de textos.
    
    Args:
        text_series (pd.Series): Serie con textos para analizar
        min_length (int): Longitud mínima de palabras a considerar
        max_words (int): Número máximo de palabras a retornar (None para todas)
        remove_stopwords (bool): Si remover stopwords en español
        
    Returns:
        dict: Diccionario con estadísticas de frecuencia de palabras
    """
    from collections import Counter
    import string
    
    # Cargar stopwords si es necesario
    stopwords = load_spanish_stopwords() if remove_stopwords else set()
    
    # Procesar todos los textos
    all_words = []
    
    for text in text_series.fillna(''):
        if pd.isna(text):
            continue
            
        # Convertir a string y limpiar
        text_str = str(text).lower()
        
        # Remover puntuación
        text_str = text_str.translate(str.maketrans('', '', string.punctuation))
        
        # Dividir en palabras
        words = text_str.split()
        
        # Filtrar palabras
        filtered_words = []
        for word in words:
            # Filtrar por longitud mínima
            if len(word) < min_length:
                continue
                
            # Filtrar stopwords
            if remove_stopwords and word in stopwords:
                continue
                
            # Filtrar tokens especiales (como [RISA_FUERTE], etc.)
            if word.startswith('[') and word.endswith(']'):
                continue
                
            # Filtrar números puros
            if word.isdigit():
                continue
                
            filtered_words.append(word)
        
        all_words.extend(filtered_words)
    
    # Calcular frecuencias
    word_counter = Counter(all_words)
    
    # Limitar número de palabras si se especifica
    if max_words:
        most_common = word_counter.most_common(max_words)
    else:
        most_common = word_counter.most_common()
    
    # Calcular estadísticas
    total_words = len(all_words)
    unique_words = len(word_counter)
    
    # Estadísticas de frecuencia
    frequencies = list(word_counter.values())
    
    if frequencies:
        avg_frequency = np.mean(frequencies)
        median_frequency = np.median(frequencies)
        std_frequency = np.std(frequencies)
        
        # Palabras que aparecen solo una vez (hapax legomena)
        hapax_count = sum(1 for freq in frequencies if freq == 1)
        hapax_percentage = (hapax_count / unique_words * 100) if unique_words > 0 else 0
        
        # Top 10 palabras más frecuentes
        top_words = dict(most_common[:10])
        
        # Distribución por rangos de frecuencia
        freq_ranges = {
            'muy_frecuentes_10_plus': sum(1 for freq in frequencies if freq >= 10),
            'frecuentes_5_9': sum(1 for freq in frequencies if 5 <= freq <= 9),
            'moderadas_2_4': sum(1 for freq in frequencies if 2 <= freq <= 4),
            'raras_1': hapax_count
        }
        
    else:
        avg_frequency = 0
        median_frequency = 0
        std_frequency = 0
        hapax_count = 0
        hapax_percentage = 0
        top_words = {}
        freq_ranges = {}
    
    return {
        'total_words': total_words,
        'unique_words': unique_words,
        'vocabulary_richness': (unique_words / total_words) if total_words > 0 else 0,
        'avg_frequency': avg_frequency,
        'median_frequency': median_frequency,
        'std_frequency': std_frequency,
        'hapax_legomena': hapax_count,
        'hapax_percentage': hapax_percentage,
        'top_words': top_words,
        'frequency_distribution': freq_ranges,
        'word_frequencies': dict(most_common),
        'total_documents': len(text_series)
    }

# =============================================================================
# ✅ FUNCIONES DE VALIDACIÓN DE CALIDAD DE DATOS
# =============================================================================


def detect_emotional_inconsistencies(df, emotion_col='emotion', sentiment_col='sentiment', threshold=0.05):
    """
    Detecta inconsistencias en el mapeo emoción-sentimiento basado en la lógica emocional.
    
    Args:
        df (pd.DataFrame): DataFrame con datos de emociones y sentimientos
        emotion_col (str): Nombre de la columna de emociones
        sentiment_col (str): Nombre de la columna de sentimientos
        threshold (float): Umbral mínimo de frecuencia para considerar inconsistencia (0-1)
        
    Returns:
        dict: Análisis de inconsistencias detectadas
    """
    # Mapeo lógico esperado de emociones a sentimientos
    expected_mappings = {
        'joy': ['positive'],
        'happiness': ['positive'],
        'love': ['positive'],
        'gratitude': ['positive'],
        'hope': ['positive'],
        'excitement': ['positive'],
        'relief': ['positive'],
        'pride': ['positive'],
        
        'sadness': ['negative'],
        'anger': ['negative'],
        'fear': ['negative'],
        'disgust': ['negative'],
        'disappointment': ['negative'],
        'shame': ['negative'],
        'guilt': ['negative'],
        'frustration': ['negative'],
        'hate': ['negative'],
        'annoyance': ['negative'],
        
        'surprise': ['positive', 'negative', 'neutral'],  # Puede ser cualquiera
        'neutral': ['neutral'],
        'confusion': ['neutral', 'negative']
    }
    
    # Crear tabla de contingencia
    contingency = pd.crosstab(df[emotion_col], df[sentiment_col])
    
    # Calcular frecuencias relativas por emoción
    frequencies = contingency.div(contingency.sum(axis=1), axis=0)
    
    inconsistencies = []
    total_inconsistent = 0
    
    for emotion in frequencies.index:
        emotion_lower = emotion.lower()
        
        # Obtener sentimientos esperados para esta emoción
        expected_sentiments = []
        for key, values in expected_mappings.items():
            if key in emotion_lower or emotion_lower in key:
                expected_sentiments = values
                break
        
        if not expected_sentiments:
            # Si no encontramos mapeo, asumir que puede ser cualquier sentimiento
            continue
            
        # Verificar inconsistencias
        emotion_data = frequencies.loc[emotion]
        
        for sentiment in emotion_data.index:
            freq = emotion_data[sentiment]
            
            # Si la frecuencia supera el umbral y el sentimiento no es esperado
            if freq >= threshold and sentiment not in expected_sentiments:
                inconsistent_count = contingency.loc[emotion, sentiment]
                inconsistencies.append({
                    'emotion': emotion,
                    'unexpected_sentiment': sentiment,
                    'frequency': freq,
                    'count': inconsistent_count,
                    'expected_sentiments': expected_sentiments
                })
                total_inconsistent += inconsistent_count
    
    # Calcular métricas generales
    total_samples = len(df)
    inconsistency_rate = total_inconsistent / total_samples if total_samples > 0 else 0
    
    return {
        'inconsistencies': inconsistencies,
        'total_inconsistent_samples': total_inconsistent,
        'total_samples': total_samples,
        'inconsistency_rate': inconsistency_rate,
        'quality_score': 1 - inconsistency_rate,
        'threshold_used': threshold
    }
    


def create_emotional_coherence_score(df, emotion_col='emotion', sentiment_col='sentiment'):
    """
    Calcula un score de coherencia emocional basado en el mapeo emoción-sentimiento.
    
    Args:
        df (pd.DataFrame): DataFrame con datos de emociones y sentimientos
        emotion_col (str): Nombre de la columna de emociones
        sentiment_col (str): Nombre de la columna de sentimientos
        
    Returns:
        dict: Score de coherencia y métricas detalladas
    """
    # Definir pesos de coherencia para cada mapeo emoción-sentimiento
    coherence_weights = {
        # Emociones claramente positivas
        ('joy', 'positive'): 1.0,
        ('happiness', 'positive'): 1.0,
        ('love', 'positive'): 1.0,
        ('gratitude', 'positive'): 1.0,
        ('hope', 'positive'): 1.0,
        ('excitement', 'positive'): 1.0,
        ('relief', 'positive'): 1.0,
        ('pride', 'positive'): 1.0,
        
        # Emociones claramente negativas
        ('sadness', 'negative'): 1.0,
        ('anger', 'negative'): 1.0,
        ('fear', 'negative'): 1.0,
        ('disgust', 'negative'): 1.0,
        ('disappointment', 'negative'): 1.0,
        ('shame', 'negative'): 1.0,
        ('guilt', 'negative'): 1.0,
        ('frustration', 'negative'): 1.0,
        ('hate', 'negative'): 1.0,
        ('annoyance', 'negative'): 1.0,
        
        # Emociones neutras
        ('neutral', 'neutral'): 1.0,
        
        # Emociones ambiguas (menor peso pero aceptables)
        ('surprise', 'positive'): 0.8,
        ('surprise', 'negative'): 0.8,
        ('surprise', 'neutral'): 0.9,
        ('confusion', 'neutral'): 0.8,
        ('confusion', 'negative'): 0.7,
        
        # Mapeos inconsistentes (peso bajo)
        ('joy', 'negative'): 0.1,
        ('sadness', 'positive'): 0.1,
        ('anger', 'positive'): 0.1,
        ('love', 'negative'): 0.2,
    }
    
    # Calcular scores para cada muestra
    coherence_scores = []
    for _, row in df.iterrows():
        emotion = row[emotion_col]
        sentiment = row[sentiment_col]
        
        # Buscar peso exacto
        key = (emotion, sentiment)
        if key in coherence_weights:
            score = coherence_weights[key]
        else:
            # Buscar coincidencias parciales
            emotion_lower = emotion.lower()
            
            # Mapeos por defecto basados en lógica
            if sentiment == 'positive':
                if any(pos in emotion_lower for pos in ['joy', 'happy', 'love', 'grat', 'hope', 'excit', 'relief', 'pride']):
                    score = 1.0
                elif any(neg in emotion_lower for neg in ['sad', 'anger', 'fear', 'disgust', 'disappoint', 'shame', 'guilt', 'frustrat', 'hate', 'annoyan']):
                    score = 0.1
                else:
                    score = 0.5  # Desconocido
            
            elif sentiment == 'negative':
                if any(neg in emotion_lower for neg in ['sad', 'anger', 'fear', 'disgust', 'disappoint', 'shame', 'guilt', 'frustrat', 'hate', 'annoyan']):
                    score = 1.0
                elif any(pos in emotion_lower for pos in ['joy', 'happy', 'love', 'grat', 'hope', 'excit', 'relief', 'pride']):
                    score = 0.1
                else:
                    score = 0.5  # Desconocido
            
            elif sentiment == 'neutral':
                if 'neutral' in emotion_lower:
                    score = 1.0
                else:
                    score = 0.6  # Neutral puede ser aceptable para muchas emociones
            
            else:
                score = 0.5  # Sentimiento desconocido
        
        coherence_scores.append(score)
    
    # Calcular métricas generales
    coherence_scores = np.array(coherence_scores)
    
    return {
        'overall_coherence_score': np.mean(coherence_scores),
        'coherence_std': np.std(coherence_scores),
        'coherence_scores': coherence_scores,
        'high_coherence_samples': np.sum(coherence_scores >= 0.8),
        'medium_coherence_samples': np.sum((coherence_scores >= 0.5) & (coherence_scores < 0.8)),
        'low_coherence_samples': np.sum(coherence_scores < 0.5),
        'total_samples': len(coherence_scores)
    }


def validate_dataset_quality(df, text_col='text', emotion_col='emotion', 
                           sentiment_col='sentiment', user_col='user', 
                           date_col='date', verbose=True):
    """
    Realiza una validación completa de la calidad del dataset.
    
    Args:
        df (pd.DataFrame): DataFrame a validar
        text_col (str): Nombre de la columna de texto
        emotion_col (str): Nombre de la columna de emociones
        sentiment_col (str): Nombre de la columna de sentimientos
        user_col (str): Nombre de la columna de usuario
        date_col (str): Nombre de la columna de fecha
        verbose (bool): Si mostrar detalles de la validación
        
    Returns:
        dict: Reporte completo de calidad del dataset
    """
    validation_results = {}
    
    if verbose:
        print("🔍 Iniciando validación de calidad del dataset...")
        print("=" * 50)
    
    # 1. Validación básica de estructura
    if verbose:
        print("\n📋 1. Validación de estructura básica")
    
    required_cols = [text_col, emotion_col, sentiment_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    validation_results['structure'] = {
        'total_samples': len(df),
        'total_columns': len(df.columns),
        'missing_required_columns': missing_cols,
        'has_all_required_columns': len(missing_cols) == 0
    }
    
    if verbose and missing_cols:
        print(f"⚠️  Columnas faltantes: {missing_cols}")
    elif verbose:
        print("✅ Todas las columnas requeridas están presentes")
    
    # 2. Validación de valores nulos
    if verbose:
        print("\n🔍 2. Validación de valores nulos")
    
    null_counts = df[required_cols].isnull().sum()
    null_percentages = (null_counts / len(df)) * 100
    
    validation_results['null_values'] = {
        'null_counts': null_counts.to_dict(),
        'null_percentages': null_percentages.to_dict(),
        'total_null_samples': df[required_cols].isnull().any(axis=1).sum()
    }
    
    if verbose:
        for col in required_cols:
            if null_counts[col] > 0:
                print(f"⚠️  {col}: {null_counts[col]} nulos ({null_percentages[col]:.1f}%)")
            else:
                print(f"✅ {col}: Sin valores nulos")
    
    # 3. Validación de diversidad de usuarios (si existe columna de usuario)
    if user_col in df.columns:
        if verbose:
            print("\n👥 3. Validación de diversidad de usuarios")
        
        unique_users = df[user_col].nunique()
        total_samples = len(df)
        avg_tweets_per_user = total_samples / unique_users if unique_users > 0 else 0
        
        # Detectar posibles bots (usuarios con muchos tweets)
        user_tweet_counts = df[user_col].value_counts()
        potential_bots = user_tweet_counts[user_tweet_counts > user_tweet_counts.quantile(0.95)]
        
        validation_results['user_diversity'] = {
            'unique_users': unique_users,
            'total_samples': total_samples,
            'diversity_ratio': unique_users / total_samples if total_samples > 0 else 0,
            'avg_tweets_per_user': avg_tweets_per_user,
            'potential_bots': len(potential_bots),
            'bot_tweets': potential_bots.sum()
        }
        
        if verbose:
            print(f"📊 Usuarios únicos: {unique_users:,}")
            print(f"📊 Ratio de diversidad: {unique_users/total_samples:.3f}")
            print(f"📊 Promedio tweets/usuario: {avg_tweets_per_user:.1f}")
            if len(potential_bots) > 0:
                print(f"⚠️  Posibles bots detectados: {len(potential_bots)}")
    
    # 4. Validación de coherencia emocional
    if verbose:
        print("\n💭 4. Validación de coherencia emocional")
    
    try:
        coherence_analysis = create_emotional_coherence_score(df, emotion_col, sentiment_col)
        validation_results['emotional_coherence'] = coherence_analysis
        
        if verbose:
            print(f"📊 Score de coherencia general: {coherence_analysis['overall_coherence_score']:.3f}")
            print(f"📊 Muestras alta coherencia: {coherence_analysis['high_coherence_samples']}")
            print(f"📊 Muestras baja coherencia: {coherence_analysis['low_coherence_samples']}")
    
    except Exception as e:
        validation_results['emotional_coherence'] = {'error': str(e)}
        if verbose:
            print(f"⚠️  Error en análisis de coherencia: {e}")
    
    # 5. Detección de inconsistencias
    if verbose:
        print("\n🔍 5. Detección de inconsistencias emocionales")
    
    try:
        inconsistency_analysis = detect_emotional_inconsistencies(df, emotion_col, sentiment_col)
        validation_results['inconsistencies'] = inconsistency_analysis
        
        if verbose:
            print(f"📊 Tasa de inconsistencia: {inconsistency_analysis['inconsistency_rate']:.1%}")
            print(f"📊 Score de calidad: {inconsistency_analysis['quality_score']:.3f}")
            
            if inconsistency_analysis['inconsistencies']:
                print(f"⚠️  Inconsistencias detectadas: {len(inconsistency_analysis['inconsistencies'])}")
            else:
                print("✅ No se detectaron inconsistencias significativas")
    
    except Exception as e:
        validation_results['inconsistencies'] = {'error': str(e)}
        if verbose:
            print(f"⚠️  Error en detección de inconsistencias: {e}")
    
    # 6. Validación de calidad del texto
    if verbose:
        print("\n📝 6. Validación de calidad del texto")
    
    text_lengths = df[text_col].str.len()
    word_counts = df[text_col].str.split().str.len()
    
    validation_results['text_quality'] = {
        'avg_text_length': text_lengths.mean(),
        'avg_word_count': word_counts.mean(),
        'empty_texts': (text_lengths == 0).sum(),
        'very_short_texts': (word_counts <= 2).sum(),
        'very_long_texts': (word_counts >= 50).sum()
    }
    
    if verbose:
        print(f"📊 Longitud promedio texto: {text_lengths.mean():.1f} caracteres")
        print(f"📊 Palabras promedio: {word_counts.mean():.1f}")
        print(f"📊 Textos muy cortos (≤2 palabras): {(word_counts <= 2).sum()}")
    
    # 7. Score general de calidad
    quality_factors = []
    
    # Factor de completitud (sin nulos)
    completeness = 1 - (validation_results['null_values']['total_null_samples'] / len(df))
    quality_factors.append(('completeness', completeness, 0.2))
    
    # Factor de coherencia emocional
    if 'emotional_coherence' in validation_results and 'overall_coherence_score' in validation_results['emotional_coherence']:
        coherence = validation_results['emotional_coherence']['overall_coherence_score']
        quality_factors.append(('coherence', coherence, 0.3))
    
    # Factor de consistencia (sin inconsistencias)
    if 'inconsistencies' in validation_results and 'quality_score' in validation_results['inconsistencies']:
        consistency = validation_results['inconsistencies']['quality_score']
        quality_factors.append(('consistency', consistency, 0.3))
    
    # Factor de diversidad de usuarios
    if 'user_diversity' in validation_results:
        diversity = min(validation_results['user_diversity']['diversity_ratio'] * 2, 1.0)  # Normalizar
        quality_factors.append(('diversity', diversity, 0.2))
    
    # Calcular score ponderado
    total_weight = sum(weight for _, _, weight in quality_factors)
    overall_quality = sum(score * weight for _, score, weight in quality_factors) / total_weight if total_weight > 0 else 0
    
    validation_results['overall_quality'] = {
        'score': overall_quality,
        'factors': {name: score for name, score, _ in quality_factors},
        'interpretation': 'Excelente' if overall_quality >= 0.8 else 
                        'Bueno' if overall_quality >= 0.6 else 
                        'Regular' if overall_quality >= 0.4 else 'Bajo'
    }
    
    if verbose:
        print(f"\n🏆 SCORE GENERAL DE CALIDAD: {overall_quality:.3f} ({validation_results['overall_quality']['interpretation']})")
        print("=" * 50)
    
    return validation_results


def process_expressive_elements(text):
    """Procesa elementos expresivos como risas, repeticiones, etc."""
    if pd.isna(text):
        return text
    
    # Procesar risas y expresiones repetitivas
    risa_patterns = [
        (r'\b(ja){3,}\b', '[RISA_FUERTE]'),      # jajaja, jajajaja
        (r'\b(je){3,}\b', '[RISA_BURLONA]'),     # jejeje, jejejeje  
        (r'\b(ji){3,}\b', '[RISA_AGUDA]'),       # jijiji, jijijiji
        (r'\b(ha){3,}\b', '[RISA_ABIERTA]'),     # hahaha, hahahaha
        (r'\b(he){3,}\b', '[RISA_NERVIOSA]'),    # hehehe, hehehehe
        (r'\b(jo){3,}\b', '[RISA_GRAVE]'),       # jojojo, jojojojo
        (r'\blol+\b', '[RISA_INTERNET]'),        # lol, lolol
        (r'\b(ay){2,}\b', '[EXCLAMACION_DOLOR]'), # ayay, ayayay
        (r'\b(oh){2,}\b', '[EXCLAMACION_SORPRESA]'), # ohoh, ojojoj
        (r'\b(wow){1,}\b', '[EXCLAMACION_ASOMBRO]'), # wow
        (r'\b(yay){1,}\b', '[EXCLAMACION_ALEGRIA]'), # yay
        (r'\b(bah){1,}\b', '[EXCLAMACION_DESPRECIO]'), # bah
        (r'\b(meh){1,}\b', '[EXCLAMACION_INDIFERENCIA]'), # meh
        (r'\b(pfff){1,}\b', '[EXCLAMACION_DESPRECIO]'), # pfff
        (r'\b(zzz){1,}\b', '[EXPRESION_SUENO]'),  # zzz
    ]
    
    # Aplicar patrones de risa y expresiones
    for pattern, replacement in risa_patterns:
        text = re.sub(pattern, f' {replacement} ', text, flags=re.IGNORECASE)
    
    # Procesar repeticiones de letras para énfasis
    emphasis_patterns = [
        (r'\b\w*([aeiou])\1{2,}\w*\b', '[ENFASIS_VOCAL]'),    # hoooola, siiii
        (r'\b\w*([bcdfghjklmnpqrstvwxyz])\1{2,}\w*\b', '[ENFASIS_CONSONANTE]'), # nooooo, yyyyy
    ]
    
    # Aplicar patrones de énfasis (pero conservar algunas palabras importantes)
    important_words = ['no', 'si', 'muy', 'que', 'por', 'para', 'con', 'sin']
    
    for pattern, replacement in emphasis_patterns:
        # Solo reemplazar si no es una palabra importante
        matches = re.finditer(pattern, text, flags=re.IGNORECASE)
        for match in reversed(list(matches)):  # Reversed para no afectar índices
            word = match.group().lower().strip()
            if not any(imp_word in word for imp_word in important_words):
                text = text[:match.start()] + f' {replacement} ' + text[match.end():]
    
    return text


def remove_spanish_stopwords_intelligent(text):
    """
    Elimina stopwords españolas de forma inteligente, preservando palabras de sentimiento.
    
    Args:
        text (str): Texto a procesar
        
    Returns:
        str: Texto sin stopwords pero con palabras de sentimiento preservadas
    """
    if pd.isna(text) or text == '':
        return ""
    
    # Convertir a string y dividir en palabras
    words = str(text).split()
    
    # Lista de stopwords españolas comunes
    spanish_stopwords = {
        # Artículos
        'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas',
        # Preposiciones
        'de', 'del', 'en', 'a', 'al', 'con', 'por', 'para', 'sin', 'sobre', 
        'bajo', 'entre', 'desde', 'hasta', 'hacia', 'ante', 'tras',
        # Pronombres
        'yo', 'tu', 'el', 'ella', 'nosotros', 'vosotros', 'ellos', 'ellas',
        'me', 'te', 'le', 'les', 'nos', 'os', 'se', 'lo', 'los', 'la', 'las',
        'mi', 'mis', 'tu', 'tus', 'su', 'sus', 'nuestro', 'nuestra', 'nuestros', 'nuestras',
        # Conjunciones
        'y', 'e', 'o', 'u', 'pero', 'sino', 'aunque', 'porque', 'que', 'si', 'como',
        # Verbos auxiliares comunes
        'es', 'son', 'era', 'fueron', 'ha', 'han', 'he', 'hemos', 'habeis', 'ser', 'estar',
        'he', 'has', 'hemos', 'habeis', 'han', 'tener', 'tiene', 'tengo', 'tienes',
        # Adverbios comunes sin carga emocional
        'donde', 'cuando', 'como', 'mientras', 'durante', 'despues', 'antes',
        # Palabras de relleno
        'pues', 'entonces', 'asi', 'ahora', 'aqui', 'ahi', 'alli', 'esto', 'eso', 'esa', 'ese',
        'esta', 'este', 'estas', 'estos', 'esas', 'esos',
        # Stopwords de redes sociales
        'rt', 'https', 'co', 'www', 'com'
    }
    
    # Palabras de sentimiento e intensificadores que DEBEMOS PRESERVAR
    sentiment_words = {
        # Negaciones (cruciales para sentimiento)
        'no', 'nunca', 'jamas', 'tampoco', 'ni', 'nada', 'nadie', 'ninguno', 'ninguna',
        # Intensificadores
        'muy', 'mucho', 'mucha', 'muchos', 'muchas', 'poco', 'poca', 'pocos', 'pocas',
        'mas', 'menos', 'mejor', 'peor', 'bastante', 'demasiado', 'tan', 'tanto', 'tanta',
        # Adjetivos de sentimiento básicos
        'bueno', 'buena', 'buenos', 'buenas', 'malo', 'mala', 'malos', 'malas',
        'bien', 'mal', 'excelente', 'horrible', 'terrible', 'genial', 'perfecto', 'perfecta',
        # Verbos de opinión
        'gusta', 'gusto', 'amo', 'amas', 'ama', 'amamos', 'aman', 'odio', 'odias', 'odia',
        'quiero', 'quieres', 'quiere', 'queremos', 'quieren', 'necesito', 'necesitas', 'necesita',
        # Emociones básicas
        'feliz', 'triste', 'enojado', 'enojada', 'alegre', 'contento', 'contenta'
    }
    
    # Filtrar palabras: eliminar stopwords pero preservar palabras de sentimiento
    filtered_words = []
    for word in words:
        word_lower = word.lower()
        # Preservar si es palabra de sentimiento O si no es stopword
        if word_lower in sentiment_words or word_lower not in spanish_stopwords:
            # También filtrar palabras muy cortas que son ruido
            if len(word) >= 2:
                filtered_words.append(word)
    
    return ' '.join(filtered_words)

def analyze_stopwords_removal_effectiveness(original_texts, filtered_texts):
    """
    Analiza la efectividad de la eliminación de stopwords.
    
    Args:
        original_texts (pd.Series): Textos originales
        filtered_texts (pd.Series): Textos después de filtrar stopwords
        
    Returns:
        dict: Estadísticas de efectividad del filtrado
    """
    
    # Calcular estadísticas de palabras
    original_word_counts = original_texts.str.split().str.len()
    filtered_word_counts = filtered_texts.str.split().str.len()
    
    # Calcular palabras eliminadas
    words_removed = (original_word_counts - filtered_word_counts).sum()
    
    # Calcular reducción promedio por texto
    reduction_per_text = ((original_word_counts - filtered_word_counts) / original_word_counts * 100).fillna(0)
    avg_reduction = reduction_per_text.mean()
    
    # Contar textos que fueron modificados (que tuvieron palabras eliminadas)
    texts_modified = (original_word_counts != filtered_word_counts).sum()
    
    # Calcular estadísticas adicionales
    total_original_words = original_word_counts.sum()
    total_filtered_words = filtered_word_counts.sum()
    global_reduction = ((total_original_words - total_filtered_words) / total_original_words * 100)
    
    return {
        'words_removed': words_removed,
        'avg_reduction': avg_reduction,
        'texts_modified': texts_modified,
        'global_reduction': global_reduction,
        'original_total_words': total_original_words,
        'filtered_total_words': total_filtered_words,
        'texts_unchanged': len(original_texts) - texts_modified,
        'avg_words_before': original_word_counts.mean(),
        'avg_words_after': filtered_word_counts.mean()
    }
    
def analyze_keywords_by_sentiment(text_series, sentiment_series, top_n=10):
    """
    Analiza las palabras más discriminativas para cada categoría de sentimiento.
    
    Args:
        text_series (pd.Series): Serie con los textos procesados
        sentiment_series (pd.Series): Serie con las etiquetas de sentimiento
        top_n (int): Número de palabras top a retornar por sentimiento
        
    Returns:
        dict: Diccionario con sentimiento como clave y lista de palabras como valor
    """
    from collections import Counter
    import pandas as pd
    
    # Diccionario para almacenar resultados
    sentiment_keywords = {}
    
    # Obtener categorías únicas de sentimiento
    unique_sentiments = sentiment_series.unique()
    
    # Para cada sentimiento, obtener las palabras más frecuentes
    for sentiment in unique_sentiments:
        # Filtrar textos por sentimiento
        sentiment_texts = text_series[sentiment_series == sentiment]
        
        # Combinar todos los textos de este sentimiento
        all_text = ' '.join(sentiment_texts.dropna().astype(str))
        
        # Dividir en palabras y filtrar palabras muy cortas
        words = [word.lower().strip() for word in all_text.split() 
                if len(word) >= 3 and word.isalpha()]
        
        # Contar frecuencias
        word_counts = Counter(words)
        
        # Obtener las top N palabras
        top_words = [word for word, count in word_counts.most_common(top_n)]
        
        # Almacenar en el diccionario
        sentiment_keywords[sentiment] = top_words
    
    return sentiment_keywords

def create_wordclouds_comparison(text_before, text_after, sentiment_labels):
    """
    Crea wordclouds comparativas mostrando el impacto del filtrado de stopwords
    por categorías de sentimiento.
    
    Args:
        text_before (pd.Series): Textos antes del filtrado (con stopwords)
        text_after (pd.Series): Textos después del filtrado (sin stopwords)
        sentiment_labels (pd.Series): Etiquetas de sentimiento
        
    Returns:
        matplotlib.figure.Figure: Figura con los wordclouds comparativos
    """
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud
    import pandas as pd
    
    # Obtener categorías únicas de sentimiento
    unique_sentiments = sentiment_labels.unique()
    n_sentiments = len(unique_sentiments)
    
    # Configurar la figura: 2 filas (antes/después) x número de sentimientos
    fig, axes = plt.subplots(2, n_sentiments, figsize=(5*n_sentiments, 10))
    
    # Si solo hay un sentimiento, asegurar que axes sea una matriz 2D
    if n_sentiments == 1:
        axes = axes.reshape(2, 1)
    
    # Configuración común para wordclouds
    wordcloud_config = {
        'width': 400,
        'height': 300,
        'background_color': 'white',
        'max_words': 50,
        'colormap': 'viridis',
        'relative_scaling': 0.5,
        'min_font_size': 8,
        'collocations': False
    }
    
    # Título general
    fig.suptitle('☁️ COMPARACIÓN DE WORDCLOUDS: ANTES vs DESPUÉS DEL FILTRADO\n' +
                 'Impacto de la eliminación de stopwords por sentimiento', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    # Generar wordclouds para cada sentimiento
    for i, sentiment in enumerate(unique_sentiments):
        # Filtrar textos por sentimiento
        mask = sentiment_labels == sentiment
        
        # FILA 1: ANTES del filtrado (con stopwords)
        text_before_sentiment = ' '.join(text_before[mask].dropna().astype(str))
        
        if text_before_sentiment.strip():
            try:
                wordcloud_before = WordCloud(**wordcloud_config).generate(text_before_sentiment)
                axes[0, i].imshow(wordcloud_before, interpolation='bilinear')
                axes[0, i].set_title(f'📄 ANTES - {sentiment.upper()}\n(Con stopwords)', 
                                   fontsize=12, fontweight='bold', pad=10)
            except ValueError:
                axes[0, i].text(0.5, 0.5, f'Texto insuficiente\npara {sentiment}', 
                              ha='center', va='center', transform=axes[0, i].transAxes,
                              fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
                axes[0, i].set_title(f'📄 ANTES - {sentiment.upper()}\n(Con stopwords)', 
                                   fontsize=12, fontweight='bold', pad=10)
        else:
            axes[0, i].text(0.5, 0.5, f'Sin datos\npara {sentiment}', 
                          ha='center', va='center', transform=axes[0, i].transAxes,
                          fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            axes[0, i].set_title(f'📄 ANTES - {sentiment.upper()}\n(Con stopwords)', 
                               fontsize=12, fontweight='bold', pad=10)
        
        axes[0, i].axis('off')
        
        # FILA 2: DESPUÉS del filtrado (sin stopwords)
        text_after_sentiment = ' '.join(text_after[mask].dropna().astype(str))
        
        if text_after_sentiment.strip():
            try:
                wordcloud_after = WordCloud(**wordcloud_config).generate(text_after_sentiment)
                axes[1, i].imshow(wordcloud_after, interpolation='bilinear')
                axes[1, i].set_title(f'🧹 DESPUÉS - {sentiment.upper()}\n(Sin stopwords)', 
                                   fontsize=12, fontweight='bold', pad=10)
            except ValueError:
                axes[1, i].text(0.5, 0.5, f'Texto insuficiente\npara {sentiment}', 
                              ha='center', va='center', transform=axes[1, i].transAxes,
                              fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
                axes[1, i].set_title(f'🧹 DESPUÉS - {sentiment.upper()}\n(Sin stopwords)', 
                                   fontsize=12, fontweight='bold', pad=10)
        else:
            axes[1, i].text(0.5, 0.5, f'Sin datos\npara {sentiment}', 
                          ha='center', va='center', transform=axes[1, i].transAxes,
                          fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            axes[1, i].set_title(f'🧹 DESPUÉS - {sentiment.upper()}\n(Sin stopwords)', 
                               fontsize=12, fontweight='bold', pad=10)
        
        axes[1, i].axis('off')
    
    # Añadir etiquetas de fila
    fig.text(0.02, 0.75, '📄 ANTES\n(Con stopwords)', fontsize=14, fontweight='bold', 
             ha='center', va='center', rotation=90)
    fig.text(0.02, 0.25, '🧹 DESPUÉS\n(Sin stopwords)', fontsize=14, fontweight='bold', 
             ha='center', va='center', rotation=90)
    
    # Añadir texto explicativo
    fig.text(0.5, 0.02, 
             '💡 INTERPRETACIÓN: La fila superior muestra palabras dominadas por stopwords comunes.\n' +
             'La fila inferior muestra el vocabulario limpio con palabras de mayor valor semántico.',
             ha='center', va='bottom', fontsize=10, style='italic',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
    
    plt.tight_layout(rect=[0.05, 0.08, 1, 0.92])
    
    return fig

def visualize_stopwords_impact(text_before, text_after, sentiment_labels):
    """
    Visualiza el impacto del filtrado de stopwords en el texto mediante
    comparaciones de longitud, distribución y efectividad por sentimiento.
    
    Args:
        text_before (pd.Series): Textos antes del filtrado de stopwords
        text_after (pd.Series): Textos después del filtrado de stopwords
        sentiment_labels (pd.Series): Etiquetas de sentimiento
        
    Returns:
        matplotlib.figure.Figure: Figura con análisis del impacto
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    import numpy as np
    
    # Crear figura con subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('📊 IMPACTO DEL FILTRADO DE STOPWORDS\n' +
                 'Análisis comparativo antes vs después del filtrado', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Calcular métricas antes y después
    length_before = text_before.str.len()
    length_after = text_after.str.len()
    words_before = text_before.str.split().str.len()
    words_after = text_after.str.split().str.len()
    
    # GRÁFICO 1: Distribución de longitud de caracteres
    ax1 = axes[0, 0]
    
    # Histogramas superpuestos
    ax1.hist(length_before, bins=30, alpha=0.6, label='Con stopwords', 
             color='lightcoral', density=True)
    ax1.hist(length_after, bins=30, alpha=0.6, label='Sin stopwords', 
             color='lightblue', density=True)
    
    # Líneas de medias
    ax1.axvline(length_before.mean(), color='red', linestyle='--', 
               label=f'Media antes: {length_before.mean():.1f}')
    ax1.axvline(length_after.mean(), color='blue', linestyle='--', 
               label=f'Media después: {length_after.mean():.1f}')
    
    ax1.set_title('📏 Distribución de Longitud (Caracteres)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Número de Caracteres', fontsize=12)
    ax1.set_ylabel('Densidad', fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # GRÁFICO 2: Distribución de número de palabras
    ax2 = axes[0, 1]
    
    # Histogramas superpuestos
    ax2.hist(words_before, bins=25, alpha=0.6, label='Con stopwords', 
             color='lightcoral', density=True)
    ax2.hist(words_after, bins=25, alpha=0.6, label='Sin stopwords', 
             color='lightblue', density=True)
    
    # Líneas de medias
    ax2.axvline(words_before.mean(), color='red', linestyle='--', 
               label=f'Media antes: {words_before.mean():.1f}')
    ax2.axvline(words_after.mean(), color='blue', linestyle='--', 
               label=f'Media después: {words_after.mean():.1f}')
    
    ax2.set_title('📝 Distribución de Número de Palabras', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Número de Palabras', fontsize=12)
    ax2.set_ylabel('Densidad', fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # GRÁFICO 3: Reducción por sentimiento
    ax3 = axes[1, 0]
    
    # Calcular reducción promedio por sentimiento
    df_temp = pd.DataFrame({
        'sentiment': sentiment_labels,
        'length_before': length_before,
        'length_after': length_after,
        'words_before': words_before,
        'words_after': words_after
    })
    
    # Calcular porcentaje de reducción por sentimiento
    reduction_by_sentiment = df_temp.groupby('sentiment').apply(
        lambda x: ((x['length_before'].mean() - x['length_after'].mean()) / 
                   x['length_before'].mean() * 100)
    ).sort_values(ascending=True)
    
    colors_sentiment = sns.color_palette("viridis", len(reduction_by_sentiment))
    bars3 = ax3.barh(range(len(reduction_by_sentiment)), reduction_by_sentiment.values, 
                     color=colors_sentiment)
    
    ax3.set_title('📉 Reducción de Longitud por Sentimiento', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Reducción Porcentual (%)', fontsize=12)
    ax3.set_ylabel('Sentimientos', fontsize=12)
    ax3.set_yticks(range(len(reduction_by_sentiment)))
    ax3.set_yticklabels(reduction_by_sentiment.index)
    
    # Agregar etiquetas de valores
    for i, bar in enumerate(bars3):
        width = bar.get_width()
        ax3.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}%', ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Línea de reducción promedio
    avg_reduction = reduction_by_sentiment.mean()
    ax3.axvline(avg_reduction, color='red', linestyle='--', alpha=0.7,
               label=f'Promedio: {avg_reduction:.1f}%')
    ax3.legend()
    ax3.grid(axis='x', alpha=0.3)
    
    # GRÁFICO 4: Métricas de efectividad
    ax4 = axes[1, 1]
    
    # Calcular métricas de efectividad
    total_chars_removed = (length_before - length_after).sum()
    total_words_removed = (words_before - words_after).sum()
    avg_char_reduction = ((length_before.mean() - length_after.mean()) / 
                         length_before.mean() * 100)
    avg_word_reduction = ((words_before.mean() - words_after.mean()) / 
                         words_before.mean() * 100)
    
    # Gráfico de barras de métricas
    metrics = ['Caracteres\nEliminados', 'Palabras\nEliminadas', 
               'Reducción\nCaracteres (%)', 'Reducción\nPalabras (%)']
    values = [total_chars_removed/1000, total_words_removed/100, 
              avg_char_reduction, avg_word_reduction]
    colors = ['lightcoral', 'lightblue', 'lightgreen', 'lightyellow']
    
    bars4 = ax4.bar(range(len(metrics)), values, color=colors, alpha=0.7)
    ax4.set_title('📊 Métricas de Efectividad del Filtrado', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Métricas', fontsize=12)
    ax4.set_ylabel('Valores (escalados)', fontsize=12)
    ax4.set_xticks(range(len(metrics)))
    ax4.set_xticklabels(metrics, fontsize=10)
    
    # Agregar etiquetas de valores
    for i, bar in enumerate(bars4):
        height = bar.get_height()
        if i < 2:  # Para caracteres y palabras (escalados)
            label = f'{values[i]*1000 if i==0 else values[i]*100:.0f}'
        else:  # Para porcentajes
            label = f'{values[i]:.1f}%'
        
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                label, ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Añadir nota explicativa
    ax4.text(0.5, -0.15, 
             '💡 Nota: Caracteres y palabras escalados (/1000 y /100) para visualización',
             ha='center', va='top', transform=ax4.transAxes, fontsize=8, style='italic')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Añadir resumen estadístico como texto
    fig.text(0.5, 0.01, 
             f'📊 RESUMEN: Reducción promedio de {avg_char_reduction:.1f}% en caracteres y ' +
             f'{avg_word_reduction:.1f}% en palabras. Total: {total_words_removed:,} palabras eliminadas.',
             ha='center', va='bottom', fontsize=10, weight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    
    return fig

def get_stopwords_removal_examples(text_before, text_after, n_examples=5):
    """
    Obtiene ejemplos de transformación de texto antes y después de la eliminación
    de stopwords para validación visual del proceso.
    
    Args:
        text_before (pd.Series): Textos antes de eliminar stopwords
        text_after (pd.Series): Textos después de eliminar stopwords
        n_examples (int): Número de ejemplos a mostrar
        
    Returns:
        list: Lista de diccionarios con ejemplos de transformación
    """
    import pandas as pd
    
    examples = []
    
    # Convertir a pandas Series si no lo son
    if not isinstance(text_before, pd.Series):
        text_before = pd.Series(text_before)
    if not isinstance(text_after, pd.Series):
        text_after = pd.Series(text_after)
    
    # Buscar ejemplos donde hubo cambios significativos
    indices_with_changes = []
    
    for i in range(min(len(text_before), len(text_after))):
        before = str(text_before.iloc[i]) if pd.notna(text_before.iloc[i]) else ""
        after = str(text_after.iloc[i]) if pd.notna(text_after.iloc[i]) else ""
        
        # Solo incluir si hubo cambios significativos
        words_before = set(before.lower().split())
        words_after = set(after.lower().split())
        removed_words = words_before - words_after
        
        if len(removed_words) > 0:  # Si se eliminaron palabras
            indices_with_changes.append(i)
    
    # Tomar una muestra representativa
    if len(indices_with_changes) > n_examples:
        # Distribuir los índices a lo largo del dataset
        step = len(indices_with_changes) // n_examples
        selected_indices = [indices_with_changes[i * step] for i in range(n_examples)]
    else:
        selected_indices = indices_with_changes[:n_examples]
    
    # Si no hay suficientes ejemplos con cambios, tomar algunos aleatorios
    if len(selected_indices) < n_examples:
        import numpy as np
        remaining_needed = n_examples - len(selected_indices)
        all_indices = list(range(min(len(text_before), len(text_after))))
        available_indices = [i for i in all_indices if i not in selected_indices]
        
        if available_indices:
            np.random.seed(42)  # Para reproducibilidad
            additional_indices = np.random.choice(
                available_indices, 
                size=min(remaining_needed, len(available_indices)), 
                replace=False
            )
            selected_indices.extend(additional_indices)
    
    # Generar ejemplos
    for idx in selected_indices:
        if idx < len(text_before) and idx < len(text_after):
            before_text = str(text_before.iloc[idx]) if pd.notna(text_before.iloc[idx]) else ""
            after_text = str(text_after.iloc[idx]) if pd.notna(text_after.iloc[idx]) else ""
            
            # Calcular palabras eliminadas
            words_before = set(before_text.lower().split())
            words_after = set(after_text.lower().split())
            removed_words = words_before - words_after
            
            # Filtrar palabras muy cortas que probablemente son ruido
            removed_words = [word for word in removed_words if len(word) > 1]
            
            example = {
                'with_stopwords': before_text,
                'without_stopwords': after_text,
                'removed_words': ', '.join(sorted(removed_words)) if removed_words else 'ninguna'
            }
            
            examples.append(example)
    
    return examples

def verify_sentiment_word_preservation(text_before, text_after):
    """
    Verifica que las palabras importantes de sentimiento se hayan preservado
    durante el proceso de eliminación de stopwords.
    
    Args:
        text_before (pd.Series): Textos antes de eliminar stopwords
        text_after (pd.Series): Textos después de eliminar stopwords
        
    Returns:
        dict: Estadísticas de preservación de palabras de sentimiento
    """
    import pandas as pd
    from collections import Counter
    
    # Definir palabras de sentimiento importantes en español
    sentiment_words = {
        # Sentimientos positivos
        'positivos': {
            'amor', 'amar', 'querer', 'adorar', 'feliz', 'alegre', 'contento', 'satisfecho',
            'excelente', 'increíble', 'fantástico', 'maravilloso', 'perfecto', 'genial',
            'bueno', 'buena', 'mejor', 'óptimo', 'hermoso', 'bello', 'precioso',
            'exitoso', 'triunfo', 'victoria', 'ganar', 'lograr', 'conseguir',
            'divertido', 'entretenido', 'emocionante', 'fascinante', 'interesante',
            'agradable', 'placentero', 'cómodo', 'relajante', 'tranquilo',
            'positivo', 'optimista', 'esperanzador', 'alentador', 'motivador'
        },
        # Sentimientos negativos
        'negativos': {
            'odio', 'odiar', 'detestar', 'aborrecer', 'triste', 'deprimido', 'melancólico',
            'terrible', 'horrible', 'espantoso', 'pésimo', 'malo', 'mala', 'peor',
            'feo', 'desagradable', 'molesto', 'irritante', 'fastidioso',
            'fracaso', 'derrota', 'perder', 'fallar', 'error', 'equivocación',
            'aburrido', 'tedioso', 'monótono', 'pesado', 'cansado',
            'incómodo', 'doloroso', 'sufrimiento', 'dolor', 'pena',
            'negativo', 'pesimista', 'desalentador', 'desmotivador', 'descorazonador',
            'enojado', 'furioso', 'molesto', 'enfadado', 'irritado'
        },
        # Intensificadores
        'intensificadores': {
            'muy', 'mucho', 'muchísimo', 'bastante', 'demasiado', 'extremadamente',
            'súper', 'ultra', 'mega', 'totalmente', 'completamente', 'absolutamente',
            'realmente', 'verdaderamente', 'increíblemente', 'enormemente'
        }
    }
    
    # Combinar todas las palabras de sentimiento
    all_sentiment_words = set()
    for category in sentiment_words.values():
        all_sentiment_words.update(category)
    
    # Convertir a pandas Series si no lo son
    if not isinstance(text_before, pd.Series):
        text_before = pd.Series(text_before)
    if not isinstance(text_after, pd.Series):
        text_after = pd.Series(text_after)
    
    # Contar palabras de sentimiento antes y después
    words_before = Counter()
    words_after = Counter()
    
    # Procesar textos antes
    for text in text_before:
        if pd.notna(text):
            words = str(text).lower().split()
            for word in words:
                # Limpiar palabra de puntuación básica
                clean_word = word.strip('.,!?;:"()[]{}')
                if clean_word in all_sentiment_words:
                    words_before[clean_word] += 1
    
    # Procesar textos después
    for text in text_after:
        if pd.notna(text):
            words = str(text).lower().split()
            for word in words:
                # Limpiar palabra de puntuación básica
                clean_word = word.strip('.,!?;:"()[]{}')
                if clean_word in all_sentiment_words:
                    words_after[clean_word] += 1
    
    # Calcular estadísticas de preservación
    preserved_count = sum(words_after.values())
    original_count = sum(words_before.values())
    lost_count = original_count - preserved_count
    
    # Calcular tasa de preservación
    preservation_rate = (preserved_count / original_count * 100) if original_count > 0 else 100.0
    
    # Identificar palabras específicas perdidas
    lost_words = []
    for word, count_before in words_before.items():
        count_after = words_after.get(word, 0)
        if count_after < count_before:
            # Añadir la palabra tantas veces como se perdió
            lost_words.extend([word] * (count_before - count_after))
    
    # Contar frecuencia de palabras perdidas y mantener solo las más frecuentes
    lost_words_counter = Counter(lost_words)
    # Mostrar solo las 10 palabras más perdidas
    most_lost = [word for word, count in lost_words_counter.most_common(10)]
    
    # Análisis por categoría
    category_analysis = {}
    for category_name, category_words in sentiment_words.items():
        cat_before = sum(words_before[word] for word in category_words if word in words_before)
        cat_after = sum(words_after[word] for word in category_words if word in words_after)
        cat_rate = (cat_after / cat_before * 100) if cat_before > 0 else 100.0
        
        category_analysis[category_name] = {
            'before': cat_before,
            'after': cat_after,
            'preservation_rate': cat_rate
        }
    
    return {
        'preserved_count': preserved_count,
        'lost_count': lost_count,
        'original_count': original_count,
        'preservation_rate': preservation_rate,
        'lost_words': most_lost,
        'category_analysis': category_analysis,
        'words_before': dict(words_before.most_common(20)),  # Top 20 para debug
        'words_after': dict(words_after.most_common(20))     # Top 20 para debug
    }
    
def analyze_text_metrics_correlation_with_sentiment(text_metrics_df, sentiment_series):
    """
    Analiza la correlación entre métricas de texto y sentimientos.
    
    Args:
        text_metrics_df (pd.DataFrame): DataFrame con métricas numéricas de texto
        sentiment_series (pd.Series): Serie con las etiquetas de sentimiento
        
    Returns:
        dict: Diccionario con correlaciones por métrica
    """
    import pandas as pd
    from scipy.stats import spearmanr, pearsonr
    from sklearn.preprocessing import LabelEncoder
    
    # Convertir sentimientos a valores numéricos para correlación
    le = LabelEncoder()
    sentiment_encoded = le.fit_transform(sentiment_series)
    
    correlation_results = {}
    
    for column in text_metrics_df.columns:
        # Obtener valores válidos (sin NaN)
        valid_mask = text_metrics_df[column].notna() & sentiment_series.notna()
        
        if valid_mask.sum() > 0:
            metric_values = text_metrics_df[column][valid_mask]
            sentiment_values = sentiment_encoded[valid_mask]
            
            # Calcular correlación de Spearman (más robusta para variables ordinales)
            try:
                correlation, p_value = spearmanr(metric_values, sentiment_values)
                correlation_results[column] = correlation
            except:
                # Fallback a correlación de Pearson si Spearman falla
                try:
                    correlation, p_value = pearsonr(metric_values, sentiment_values)
                    correlation_results[column] = correlation
                except:
                    correlation_results[column] = 0.0
        else:
            correlation_results[column] = 0.0
    
    return correlation_results

# Función para limpiar texto básico para wordcloud
def clean_text_for_wordcloud(text):
    """Limpieza básica del texto para wordcloud"""
    if pd.isna(text):
        return ""
    
    # Convertir a string y minúsculas
    text = str(text).lower()
    
    # Remover URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remover menciones y hashtags para el análisis general
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Remover puntuación excesiva pero mantener algunas para contexto
    text = re.sub(r'[^\w\s\náéíóúñ]', ' ', text)
    
    # Remover espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Función para obtener palabras frecuentes
def get_top_words(text_series, n=20):
    """Obtiene las palabras más frecuentes de una serie de texto"""
    all_text = ' '.join(text_series.dropna())
    words = all_text.split()
    
    # Filtrar palabras muy cortas y comunes
    stop_words = {'de', 'la', 'que', 'el', 'en', 'y', 'a', 'es', 'se', 'no', 'te', 'lo', 'le', 
                  'da', 'su', 'por', 'son', 'con', 'para', 'una', 'del', 'las', 'al', 'un',
                  'me', 'mi', 'tu', 'si', 'yo', 'ya', 'he', 'ha', 'mas', 'muy', 'o', 'pero',
                  'como', 'todo', 'esta', 'ese', 'tan', 'fue', 'ser', 'han', 'his', 'que',
                  'rt', 'https', 'co', 'www', 't'}
    
    filtered_words = [word for word in words if len(word) > 2 and word.lower() not in stop_words]
    
    return Counter(filtered_words).most_common(n)

# Función mejorada para parsear fechas con formato complejo
def parse_complex_date(date_string):
    """
    Parsea fechas con formato: "Jan 6, 2024 · 2:53 AM UTC"
    """
    import re
    from datetime import datetime
    
    try:
        # Limpiar la cadena de fecha
        if pd.isna(date_string) or date_string == '':
            return pd.NaT
        
        # Convertir a string si no lo es
        date_str = str(date_string).strip()
        
        # Detectar el patrón: "Month Day, Year · Time AM/PM UTC"
        # Ejemplo: "Jan 6, 2024 · 2:53 AM UTC"
        pattern = r'([A-Za-z]+)\s+(\d+),\s+(\d+)\s*·\s*(\d+):(\d+)\s*(AM|PM)\s*UTC'
        match = re.match(pattern, date_str)
        
        if match:
            month_name, day, year, hour, minute, am_pm = match.groups()
            
            # Convertir nombres de mes abreviados
            month_mapping = {
                'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
            }
            
            month = month_mapping.get(month_name, 1)
            
            # Convertir hora a formato 24h
            hour = int(hour)
            if am_pm.upper() == 'PM' and hour != 12:
                hour += 12
            elif am_pm.upper() == 'AM' and hour == 12:
                hour = 0
            
            # Crear objeto datetime
            parsed_date = datetime(
                year=int(year),
                month=month,
                day=int(day),
                hour=hour,
                minute=int(minute)
            )
            
            return parsed_date
        else:
            # Intentar otros formatos comunes
            try:
                return pd.to_datetime(date_str)
            except:
                return pd.NaT
                
    except Exception as e:
        print(f"   ⚠️ Error parseando fecha '{date_string}': {e}")
        return pd.NaT
    
# =============================================================================
# 🔍 FUNCIÓN DE LIMPIEZA INTELIGENTE BASADA EN EDA
# =============================================================================

def clean_text_intelligent(text):
    """
    Función de limpieza inteligente basada en hallazgos del EDA.
    Conserva contexto de redes sociales mientras elimina ruido específico.
    """
    if pd.isna(text) or text == '':
        return ""
    
    # Convertir a string
    text = str(text)
    
    # 1. ELIMINAR URLs (HALLAZGO EDA: Ruido sin valor semántico)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+\.com\S*', '', text)  # Dominios adicionales
    
    # 2. ELIMINAR MENCIONES ESPECÍFICAS pero conservar indicador
    # (HALLAZGO EDA: 15.2% tweets con menciones, asociadas con críticas)
    text = re.sub(r'@\w+', ' [MENCION] ', text)
    
    # 3. CONSERVAR HASHTAGS COMO TEXTO (HALLAZGO EDA: Valiosos para contexto)
    # Convertir #hashtag a "hashtag" para conservar significado semántico
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # 4. NORMALIZAR CARACTERES ESPECIALES Y ACENTOS
    # Conservar caracteres españoles pero normalizar variaciones
    replacements = {
        'á': 'a', 'é': 'e', 'í': 'i', 'ó': 'o', 'ú': 'u',
        'Á': 'A', 'É': 'E', 'Í': 'I', 'Ó': 'O', 'Ú': 'U',
        'ñ': 'ñ', 'Ñ': 'Ñ',  # Conservar ñ (importante en español)
        'ü': 'u', 'Ü': 'U'
    }
    
    for original, replacement in replacements.items():
        text = text.replace(original, replacement)
    
    # 5. PRESERVAR PUNTUACIÓN EMOCIONAL (HALLAZGO EDA: Indicadores de intensidad)
    # Normalizar múltiples signos pero conservar información emocional
    text = re.sub(r'!{2,}', ' [EXCLAMACION_MULTIPLE] ', text)  # !!!, !!!!, etc.
    text = re.sub(r'\?{2,}', ' [PREGUNTA_MULTIPLE] ', text)    # ???, ????, etc.
    text = re.sub(r'\.{3,}', ' [PUNTOS_SUSPENSIVOS] ', text)   # ..., ...., etc.
    
    # 6. LIMPIAR CARACTERES DE CONTROL Y UNICODE PROBLEMÁTICO
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)  # Caracteres de control
    text = re.sub(r'[^\w\s\náéíóúñÑ\[\]¡¿!?.,;:]', ' ', text)  # Solo caracteres válidos
    
    # 7. NORMALIZAR ESPACIOS Y FORMATO
    text = re.sub(r'\s+', ' ', text)  # Múltiples espacios a uno solo
    text = text.strip()  # Eliminar espacios al inicio y final
    
    # 8. CONVERTIR A MINÚSCULAS (HALLAZGO EDA: Consistencia para análisis)
    text = text.lower()
    
    # 9. ELIMINAR PALABRAS MUY CORTAS QUE SON RUIDO
    words = text.split()
    words = [word for word in words if len(word) >= 2]  # Mínimo 2 caracteres
    text = ' '.join(words)
    
    return text

def analyze_top_words_by_sentiment(df, text_column, sentiment_column, top_n=20):
    """
    Analiza las palabras más frecuentes por sentimiento para identificar ruido contextual.
    """
    from collections import Counter
    import pandas as pd
    
    results = {}
    
    for sentiment in df[sentiment_column].unique():
        # Filtrar textos por sentimiento
        sentiment_texts = df[df[sentiment_column] == sentiment][text_column]
        
        # Unir todos los textos y dividir en palabras
        all_words = []
        for text in sentiment_texts.dropna():
            if isinstance(text, str):
                all_words.extend(text.split())
        
        # Contar frecuencias
        word_freq = Counter(all_words)
        results[sentiment] = word_freq.most_common(top_n)
        
        print(f"\n📊 TOP {top_n} PALABRAS - {sentiment.upper()}:")
        for i, (word, freq) in enumerate(word_freq.most_common(top_n), 1):
            print(f"   {i:2d}. {word:<15} ({freq:>4d} veces)")
    
    return results

def remove_contextual_stopwords(text, stopwords_list):
    """
    Elimina stopwords contextuales manteniendo la estructura del texto.
    """
    if pd.isna(text) or not isinstance(text, str):
        return text
    
    words = text.split()
    filtered_words = [word for word in words if word.lower() not in stopwords_list]
    return ' '.join(filtered_words)


def identify_contextual_stopwords(word_freq_dict, min_frequency=50, ubiquity_threshold=0.8):
    """
    Identifica palabras que aparecen frecuentemente en todos los sentimientos
    (candidatas a stopwords contextuales).
    """
    import pandas as pd
    
    # Crear DataFrame con frecuencias por sentimiento
    all_words = set()
    for sentiment_words in word_freq_dict.values():
        all_words.update([word for word, freq in sentiment_words])
    
    word_analysis = []
    sentiments = list(word_freq_dict.keys())
    
    for word in all_words:
        word_data = {'word': word}
        total_freq = 0
        sentiments_present = 0
        
        for sentiment in sentiments:
            freq = 0
            for w, f in word_freq_dict[sentiment]:
                if w == word:
                    freq = f
                    break
            
            word_data[f'freq_{sentiment}'] = freq
            total_freq += freq
            if freq > 0:
                sentiments_present += 1
        
        word_data['total_frequency'] = total_freq
        word_data['sentiment_ubiquity'] = sentiments_present / len(sentiments)
        word_analysis.append(word_data)
    
    # Convertir a DataFrame y filtrar candidatos
    df_words = pd.DataFrame(word_analysis)
    
    # Filtrar palabras candidatas a stopwords contextuales
    contextual_stopwords_candidates = df_words[
        (df_words['total_frequency'] >= min_frequency) & 
        (df_words['sentiment_ubiquity'] >= ubiquity_threshold)
    ].sort_values('total_frequency', ascending=False)
    
    return contextual_stopwords_candidates