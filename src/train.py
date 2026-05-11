import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import tensorflow as tf

import config
from preprocessing import TextPreprocessor, load_glove_embeddings
from model import build_model

def train():
    print("Loading data...")
    df = pd.read_csv(config.DATASET_PATH)
    texts = df['text'].values
    labels = df['label'].values
    
    # Preprocess text
    print("Preprocessing text...")
    preprocessor = TextPreprocessor()
    preprocessor.fit(texts)
    X = preprocessor.transform(texts)
    y = labels
    
    # Save tokenizer
    tokenizer_path = os.path.join(config.MODEL_DIR, 'tokenizer.pkl')
    preprocessor.save(tokenizer_path)
    print(f"Tokenizer saved to {tokenizer_path}")
    
    # Train/Val split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vocab_size = preprocessor.get_vocab_size()
    
    # Calculate class weights
    print("Calculating class weights to handle imbalance...")
    weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_dict = dict(enumerate(weights))
    
    # Load GloVe embeddings
    if not os.path.exists(config.GLOVE_PATH):
        print("GloVe embeddings not found! Please run 'python scripts/download_glove.py' first.")
        return
        
    embedding_matrix = load_glove_embeddings(preprocessor.tokenizer.word_index, config.GLOVE_PATH)
    
    # --- Phase 1: Train with Frozen Embeddings ---
    print("\n" + "="*50)
    print("Phase 1: Training with frozen GloVe embeddings")
    print("="*50)
    
    model = build_model(
        vocab_size=vocab_size,
        embedding_matrix=embedding_matrix,
        trainable_embeddings=False
    )
    model.summary()
    
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    checkpoint_path = os.path.join(config.MODEL_DIR, 'best_model.h5')
    
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
    ]
    
    print("Starting Phase 1 training...")
    history1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.FROZEN_EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weights_dict,
        callbacks=callbacks
    )
    
    # --- Phase 2: Fine-Tuning ---
    print("\n" + "="*50)
    print("Phase 2: Fine-tuning the embedding layer")
    print("="*50)
    
    # Unfreeze the embedding layer
    model.get_layer('glove_embedding').trainable = True
    
    # Recompile with a lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), # Lower LR
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    
    print("Starting Phase 2 training...")
    history2 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.FINE_TUNE_EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weights_dict,
        callbacks=callbacks
    )
    
    print("Training complete! Model saved to:", checkpoint_path)

if __name__ == "__main__":
    train()
