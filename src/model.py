import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
import config

def build_model(vocab_size, embedding_matrix=None, trainable_embeddings=False):
    model = Sequential()
    
    # Embedding Layer
    if embedding_matrix is not None:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=config.EMBEDDING_DIM,
            weights=[embedding_matrix],
            input_length=config.MAX_SEQUENCE_LENGTH,
            trainable=trainable_embeddings,
            name='glove_embedding',
            mask_zero=True
        ))
    else:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=config.EMBEDDING_DIM,
            input_length=config.MAX_SEQUENCE_LENGTH,
            trainable=True,
            name='embedding',
            mask_zero=True
        ))
        
    # 2-Layer Stacked LSTM with Dropout
    model.add(LSTM(128, return_sequences=True, name='lstm_1'))
    model.add(Dropout(0.5, name='dropout_1'))
    
    model.add(LSTM(64, return_sequences=False, name='lstm_2'))
    model.add(Dropout(0.5, name='dropout_2'))
    
    # Output Layer
    model.add(Dense(config.NUM_CLASSES, activation='softmax', name='output'))
    
    # Compile the model
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
