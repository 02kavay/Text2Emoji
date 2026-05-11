import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os
import re

import config

class TextPreprocessor:
    def __init__(self):
        self.tokenizer = Tokenizer(num_words=config.MAX_VOCAB_SIZE, oov_token='<OOV>')
        
        # Download NLTK data if not present
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')
            
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        # Convert to lowercase
        text = str(text).lower()
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text

    def remove_stopwords(self, text):
        tokens = word_tokenize(text)
        filtered_tokens = [word for word in tokens if word not in self.stop_words]
        return ' '.join(filtered_tokens)

    def fit(self, texts):
        cleaned_texts = [self.remove_stopwords(self.clean_text(text)) for text in texts]
        self.tokenizer.fit_on_texts(cleaned_texts)

    def transform(self, texts):
        cleaned_texts = [self.remove_stopwords(self.clean_text(text)) for text in texts]
        sequences = self.tokenizer.texts_to_sequences(cleaned_texts)
        padded_sequences = pad_sequences(sequences, maxlen=config.MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
        return padded_sequences
    
    def get_vocab_size(self):
        # Add 1 for padding token (0)
        return min(len(self.tokenizer.word_index) + 1, config.MAX_VOCAB_SIZE)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as handle:
            pickle.dump(self.tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path):
        with open(path, 'rb') as handle:
            self.tokenizer = pickle.load(handle)

def load_glove_embeddings(word_index, filepath):
    embeddings_index = {}
    print("Loading GloVe embeddings...")
    with open(filepath, encoding="utf8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs
            
    print(f"Found {len(embeddings_index)} word vectors.")

    vocab_size = min(len(word_index) + 1, config.MAX_VOCAB_SIZE)
    embedding_matrix = np.zeros((vocab_size, config.EMBEDDING_DIM))
    
    hits = 0
    misses = 0
    for word, i in word_index.items():
        if i >= config.MAX_VOCAB_SIZE:
            continue
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            # Words not found in embedding index will be all-zeros.
            embedding_matrix[i] = embedding_vector
            hits += 1
        else:
            misses += 1
            
    print(f"Converted {hits} words ({misses} misses)")
    return embedding_matrix
