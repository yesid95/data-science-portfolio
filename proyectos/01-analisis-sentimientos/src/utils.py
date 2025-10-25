# utils.py

def clean_text(text):
    """
    Limpia el texto eliminando caracteres no deseados y convirtiéndolo a minúsculas.
    
    Args:
        text (str): Texto a limpiar.
    
    Returns:
        str: Texto limpio.
    """
    import re
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # Eliminar URLs
    text = re.sub(r'\@\w+|\#', '', text)  # Eliminar menciones y hashtags
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Eliminar caracteres no alfabéticos
    return text.lower().strip()

def analyze_sentiment(text):
    """
    Analiza el sentimiento del texto utilizando TextBlob y VADER.
    
    Args:
        text (str): Texto a analizar.
    
    Returns:
        dict: Resultados del análisis de sentimiento.
    """
    from textblob import TextBlob
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    
    # Análisis con TextBlob
    blob = TextBlob(text)
    textblob_sentiment = blob.sentiment
    
    # Análisis con VADER
    analyzer = SentimentIntensityAnalyzer()
    vader_sentiment = analyzer.polarity_scores(text)
    
    return {
        'textblob': {
            'polarity': textblob_sentiment.polarity,
            'subjectivity': textblob_sentiment.subjectivity
        },
        'vader': vader_sentiment
    }

def visualize_sentiment(sentiment_results):
    """
    Visualiza los resultados del análisis de sentimiento.
    
    Args:
        sentiment_results (dict): Resultados del análisis de sentimiento.
    """
    import matplotlib.pyplot as plt
    
    labels = list(sentiment_results.keys())
    values = [result['compound'] for result in sentiment_results.values()]
    
    plt.bar(labels, values, color=['blue', 'orange'])
    plt.title('Resultados del Análisis de Sentimiento')
    plt.ylabel('Puntuación de Sentimiento')
    plt.show()