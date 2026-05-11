# Text2Emoji: Emoji Prediction from Text

This project implements a deep learning NLP model that predicts emojis from raw text input.

## Features
- **Architecture**: 2-layer stacked LSTM with dropout regularization.
- **Embeddings**: 100-dimensional GloVe embeddings trained on 6B tokens.
- **Preprocessing**: End-to-end pipeline with tokenization, sequence padding, stop-word removal, and OOV handling.
- **Output**: Classification across 13 standard emoji categories.

## Categories

The model supports the following 13 emoji categories:
1. ❤️ Love
2. 😂 Laughter
3. 😢 Sadness
4. 😡 Anger
5. 😮 Surprise
6. 👍 Approval
7. 🔥 Excitement
8. 😎 Cool/Confident
9. 🙏 Gratitude
10. 😍 Admiration
11. 💀 Humor/Sarcasm
12. 😴 Boredom
13. 🎉 Celebration

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download NLTK data** (done automatically in code, but can be done manually):
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('punkt')
   ```

3. **Download GloVe Embeddings**:
   Run the following script to download and extract the 100d GloVe embeddings to the `data/` directory:
   ```bash
   python scripts/download_glove.py
   ```

## Usage

1. **Train the Model**:
   Training is done in two phases: first with frozen GloVe embeddings, then fine-tuned.
   ```bash
   python src/train.py
   ```

2. **Predict**:
   Test the model with your own text:
   ```bash
   python src/predict.py
   ```
