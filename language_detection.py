"""
Language Detection Module

Unified interface for 5 language detection methods: Lingua, FastText, langdetect, langid, CLD3.
Each function returns (language_code, confidence_score, processing_time).
"""

import time
from lingua import Language, LanguageDetectorBuilder
import fasttext
from langdetect import detect, detect_langs
import langid
import gcld3

# Initialize detectors globally
lingua_detector = LanguageDetectorBuilder.from_all_languages().build()

# Configure CLD3 with byte limits
gcld3_detector = gcld3.NNetLanguageIdentifier(min_num_bytes=0, max_num_bytes=1000)

# Load FastText model
try:
    fasttext_model = fasttext.load_model('models/lid.176.bin')
except Exception as e:
    print(f"FastText model not found: {e}")
    print("Download the model from: https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin")
    fasttext_model = None

# Configure langdetect for reproducible results
from langdetect import DetectorFactory
DetectorFactory.seed = 0


def detect_language_lingua(text):
    """
    Detects language using Lingua rule-based detector.
    Returns (language_code, probability, elapsed_time) or ('', 0.0, 0.0) on error.
    """
    try:
        # Start timing for performance measurement
        start_time = time.time()

        # Get confidence values for all possible languages (sorted by confidence)
        detected_languages = lingua_detector.compute_language_confidence_values(text)

        # Calculate processing time
        elapsed_time = time.time() - start_time

        # Extract the most likely language (first in sorted list)
        # Convert from Lingua's enum to lowercase ISO 639-1 code
        lingua_language = detected_languages[0].language.iso_code_639_1.name.lower()
        probability = detected_languages[0].value

        return lingua_language, probability, elapsed_time
    except Exception as e:
        # Handle cases like empty text, initialization errors, or unsupported languages
        print(f"Lingua language detection error: {e}")
        return '', 0.0, 0.0


def detect_language_fasttext(text):
    """
    Detects language using FastText neural model.
    Returns (language_code, probability, elapsed_time) or ('', 0.0, 0.0) on error.
    """
    try:
        # Check if model is available (might be None if loading failed during initialization)
        if fasttext_model is None:
            return '', 0.0, 0.0
            
        # Start timing for performance measurement
        start_time = time.time()

        # Get prediction from FastText model
        # Returns arrays: labels like ['__label__en'] and confidence scores
        label, confidence = fasttext_model.predict(text)

        # Calculate processing time
        elapsed_time = time.time() - start_time

        # Clean up the label by removing FastText's '__label__' prefix
        language = label[0].replace('__label__', '')
        probability = confidence[0]  # Extract confidence score from array

        return language, probability, elapsed_time
    except Exception as e:
        # Handle model errors, invalid input, or prediction failures
        print(f"FastText language detection error: {e}")
        return '', 0.0, 0.0


def detect_language_langdetect(text):
    """
    Detects language using langdetect (Google's n-gram based detector).
    Returns (language_code, probability, elapsed_time) or ('', 0.0, 0.0) on error.
    """
    try:
        # Start timing for performance measurement
        start_time = time.time()

        # Get language detection results with probabilities
        # Returns a list of DetectedLanguage objects sorted by probability
        detected_langs = detect_langs(text)

        # Calculate processing time
        elapsed_time = time.time() - start_time

        # Extract the most probable language (first in the sorted list)
        language = detected_langs[0].lang      # ISO 639-1 language code
        probability = detected_langs[0].prob   # Confidence probability

        return language, probability, elapsed_time
    except Exception as e:
        # Handle cases like text too short, no features detected, or initialization errors
        # Silently fail to avoid spam in batch processing scenarios
        return '', 0.0, 0.0


def detect_language_langid(text):
    """
    Detects language using langid.py's Naive Bayes classifier.
    Returns (language_code, probability, elapsed_time) or ('', 0.0, 0.0) on error.
    """
    try:
        # Start timing for performance measurement
        start_time = time.time()

        # Get ranked language predictions with log-likelihood scores
        # Returns list of (language_code, log_score) tuples sorted by confidence
        all_scores = langid.rank(text)

        # Extract the top prediction (highest confidence)
        language, raw_score = all_scores[0]

        # Convert log-likelihood scores to proper probabilities
        # Step 1: Convert log scores to exponential values (reverse log transformation)
        exp_scores = [pow(10, score) for _, score in all_scores]
        total = sum(exp_scores)

        # Step 2: Normalize to get probability distribution (softmax-like)
        if total > 0:
            probs = [s / total for s in exp_scores]
            probability = probs[0]  # Get probability of the top prediction
        else:
            probability = 0.0  # Fallback if normalization fails

        # Calculate processing time
        elapsed_time = time.time() - start_time

        return language, probability, elapsed_time
    except Exception as e:
        # Handle classification errors, empty text, or model issues
        print(f"langid language detection error: {e}")
        return '', 0.0, 0.0


def detect_language_cld3(text):
    """
    Detects language using Google's CLD3 neural detector.
    Returns (language_code, probability, elapsed_time) or ('', 0.0, 0.0) on error.
    """
    try:
        # Start timing for performance measurement
        start_time = time.time()
        
        # Use CLD3's neural network model to detect language
        # FindLanguage returns a LanguageResult object with language and probability
        result = gcld3_detector.FindLanguage(text)

        # Calculate processing time
        elapsed_time = time.time() - start_time

        # Extract results from the LanguageResult object
        language = result.language      # Language code (e.g., 'en', 'de', etc.)
        probability = result.probability # Confidence score from neural network

        return language, probability, elapsed_time
    except Exception as e:
        # Handle neural network errors, invalid input, or detector initialization issues
        print(f"CLD3 language detection error: {e}")
        return '', 0.0, 0.0
