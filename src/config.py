import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

GLOVE_PATH = os.path.join(DATA_DIR, 'glove.6B.100d.txt')
DATASET_PATH = os.path.join(DATA_DIR, 'full_dataset.csv')

# Hyperparameters
MAX_VOCAB_SIZE = 30000
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100

# Training params
BATCH_SIZE = 64
FROZEN_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
LEARNING_RATE = 1e-3

# Categories
CATEGORIES = [
    '❤️ Love',
    '😂 Laughter',
    '😢 Sadness',
    '😡 Anger',
    '😮 Surprise',
    '👍 Approval',
    '🔥 Excitement',
    '😎 Cool/Confident',
    '🙏 Gratitude',
    '😍 Admiration',
    '💀 Humor/Sarcasm',
    '😴 Boredom',
    '🎉 Celebration'
]
NUM_CLASSES = len(CATEGORIES)
