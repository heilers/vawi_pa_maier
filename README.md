# Language identification in short texts: An experimental comparison of open source models based on song titles

VAWI Project Work

## Overview

This project experimentally compares five different open-source models for language identification in short texts, specifically song titles. The study analyzes the accuracy and reliability of various language detection approaches.

## Models

The project evaluates the following five language detection models:

1. **Lingua** - Rule-based detector
2. **FastText** - Facebook's neural language identification model
3. **langdetect** - Google's language detection library (Python port)
4. **langid.py** - Naive Bayes classifier for language identification
5. **CLD3** - Google's Compact Language Detector v3

## Project Structure

- `language_detection.py` - Core module with all five language detection models
- `language_detection_analysis.py` - Statistical analysis and model evaluation
- `language_detection_dataset.py` - Batch processing of song titles from database
- `data/` - Dataset
- `results/` - Analysis results, plots and confusion matrices

## Installation

### Requirements

- Python 3.9
- Dependencies listed in environment.yml

### Setup

1. Clone this repository
2. Install the required packages:
   ```bash
   conda env create -f environment.yml
   ```

### Model-specific Installation

#### FastText Language Model
Download the pre-trained FastText language identification model:
```bash
mkdir -p models
wget -O models/lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
```

#### CLD3 for macOS
If you encounter issues installing gcld3 on macOS, use the following commands:
```bash
brew unlink protobuf  
brew link --overwrite protobuf@21

export PATH="/opt/homebrew/opt/protobuf@21/bin:$PATH"
export CPLUS_INCLUDE_PATH="/opt/homebrew/opt/protobuf@21/include"
export LIBRARY_PATH="/opt/homebrew/opt/protobuf@21/lib"
export LDFLAGS="-L/opt/homebrew/opt/protobuf@21/lib"
export CPPFLAGS="-I/opt/homebrew/opt/protobuf@21/include"
export PKG_CONFIG_PATH="/opt/homebrew/opt/protobuf@21/lib/pkgconfig"

pip install --no-build-isolation --use-pep517 gcld3
```

## License

This project is developed as academic research for educational purposes.