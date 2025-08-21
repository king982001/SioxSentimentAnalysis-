import os
from textblob import TextBlob
import whisper

# Load Whisper model once
model = whisper.load_model("base")

def transcribe_audio(file_path):
    """Transcribe audio using Whisper"""
    result = model.transcribe(file_path)
    transcript = result["text"]
    return transcript

def analyze_sentiment(text):
    """Perform semantic analysis using TextBlob"""
    blob = TextBlob(text)
    # Overall sentiment polarity
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        overall_label = "POSITIVE"
    elif polarity < -0.1:
        overall_label = "NEGATIVE"
    else:
        overall_label = "NEUTRAL"

    semantic_analysis = [{"label": overall_label, "score": abs(polarity)}]

    # Word-level sentiment
    word_sentiments = []
    for word in text.split():
        word_polarity = TextBlob(word).sentiment.polarity
        if word_polarity > 0.1:
            label = "POSITIVE"
        elif word_polarity < -0.1:
            label = "NEGATIVE"
        else:
            label = "NEUTRAL"
        word_sentiments.append({"word": word, "label": label, "score": abs(word_polarity)})

    return semantic_analysis, word_sentiments