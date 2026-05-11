import os
import numpy as np
import tensorflow as tf

import config
from preprocessing import TextPreprocessor

def load_inference_model():
    model_path = os.path.join(config.MODEL_DIR, 'best_model.h5')
    tokenizer_path = os.path.join(config.MODEL_DIR, 'tokenizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        print("Model or tokenizer not found. Please run 'python src/train.py' first.")
        return None, None
        
    model = tf.keras.models.load_model(model_path)
    
    preprocessor = TextPreprocessor()
    preprocessor.load(tokenizer_path)
    
    return model, preprocessor

def predict_emoji(text, model, preprocessor):
    # Preprocess
    seq = preprocessor.transform([text])
    
    # Predict
    preds = model.predict(seq, verbose=0)
    class_idx = np.argmax(preds[0])
    confidence = np.max(preds[0])
    
    return config.CATEGORIES[class_idx], confidence

def main():
    print("Loading Text2Emoji model...")
    model, preprocessor = load_inference_model()
    
    if model is None:
        return
        
    print("\nModel loaded successfully! (Type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        text = input("\nEnter text: ")
        if text.lower() in ['quit', 'exit', 'q']:
            break
            
        emoji, conf = predict_emoji(text, model, preprocessor)
        print(f"Predicted Emoji: {emoji} (Confidence: {conf:.2%})")

if __name__ == "__main__":
    main()
