import string
#defining the function to remove punctuation
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer
import re
import os

# Download NLTK data only if not already present (non-blocking, with timeout)
# Use lazy loading to avoid blocking on import
_nltk_data_loaded = False

def _ensure_nltk_data():
    """Ensure NLTK data is available, download if needed (lazy loading)."""
    global _nltk_data_loaded
    if _nltk_data_loaded:
        return
    
    try:
        # Check if punkt is available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            try:
                nltk.download('punkt', quiet=True)
            except Exception as e:
                print(f"Warning: Could not download NLTK punkt: {e}. Some features may not work.")
        
        # Check if stopwords is available
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            try:
                nltk.download('stopwords', quiet=True)
            except Exception as e:
                print(f"Warning: Could not download NLTK stopwords: {e}. Some features may not work.")
        
        _nltk_data_loaded = True
    except Exception as e:
        print(f"Warning: NLTK data check failed: {e}. Continuing without NLTK features.")
        _nltk_data_loaded = True  # Mark as loaded to avoid repeated attempts

# Initialize stemmer (was missing)
stemmer = PorterStemmer()

def remove_whitespace(text):
    return text.strip()

def lowering(text):
    return text.lower()

def remove_numbers(text):
    return re.sub(r'\d+', '', text)

def remove_punctuation(text):
    return "".join([i for i in text if i not in string.punctuation])

def remove_stopword(text):
    _ensure_nltk_data()  # Lazy load NLTK data
    try:
        tokens = word_tokenize(text)
        english_stopwords = stopwords.words('english')
        tokens_wo_stopwords = [t for t in tokens if t not in english_stopwords]
        return " ".join(tokens_wo_stopwords)
    except Exception as e:
        # Fallback: return text without stopword removal if NLTK fails
        print(f"Warning: Stopword removal failed: {e}. Returning text as-is.")
        return text

def stem_words(text):
    _ensure_nltk_data()  # Lazy load NLTK data
    try:
        word_tokens = word_tokenize(text)
        stems = [stemmer.stem(word) for word in word_tokens]
        return " ".join(stems)
    except Exception as e:
        # Fallback: return text without stemming if NLTK fails
        print(f"Warning: Stemming failed: {e}. Returning text as-is.")
        return text
 
def text_preprocessing(text):
    text_1 = remove_whitespace(text)
    text_2 = lowering(text_1)
    text_3 = remove_numbers(text_2)
    text_4 = remove_punctuation(text_3)
    text_5 = remove_stopword(text_4)
    return text_5