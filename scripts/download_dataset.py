import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

def main():
    print("Downloading GoEmotions dataset from Hugging Face...")
    try:
        dataset = load_dataset("go_emotions")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure you have internet access and run 'pip install datasets pyarrow'")
        return

    # GoEmotions has 28 labels. We will map them to our 13 categories.
    # Our categories:
    # 0: Love, 1: Laughter, 2: Sadness, 3: Anger, 4: Surprise, 5: Approval, 
    # 6: Excitement, 7: Cool/Confident, 8: Gratitude, 9: Admiration, 
    # 10: Humor/Sarcasm, 11: Boredom, 12: Celebration

    go_emotions_mapping = {
        0: 9,   # admiration -> Admiration
        1: 1,   # amusement -> Laughter
        2: 3,   # anger -> Anger
        3: 3,   # annoyance -> Anger
        4: 5,   # approval -> Approval
        5: 0,   # caring -> Love
        6: 4,   # confusion -> Surprise
        8: 0,   # desire -> Love
        9: 2,   # disappointment -> Sadness
        10: 3,  # disapproval -> Anger
        11: 3,  # disgust -> Anger
        12: 10, # embarrassment -> Humor/Sarcasm
        13: 6,  # excitement -> Excitement
        14: 4,  # fear -> Surprise
        15: 8,  # gratitude -> Gratitude
        16: 2,  # grief -> Sadness
        17: 12, # joy -> Celebration
        18: 0,  # love -> Love
        20: 7,  # optimism -> Cool/Confident
        21: 7,  # pride -> Cool/Confident
        22: 4,  # realization -> Surprise
        23: 12, # relief -> Celebration
        24: 2,  # remorse -> Sadness
        25: 2,  # sadness -> Sadness
        26: 4,  # surprise -> Surprise
        27: 11  # neutral -> Boredom
    }

    texts = []
    labels = []

    # Process all splits (train, validation, test)
    for split in ['train', 'validation', 'test']:
        print(f"Processing {split} split...")
        for item in tqdm(dataset[split]):
            text = item['text']
            # GoEmotions allows multiple labels. We just take the first one for simplicity.
            if len(item['labels']) > 0:
                go_label = item['labels'][0]
                
                # If the label maps to one of our 13 categories, keep it
                if go_label in go_emotions_mapping:
                    mapped_label = go_emotions_mapping[go_label]
                    texts.append(text)
                    labels.append(mapped_label)

    # Create a DataFrame
    df = pd.DataFrame({'text': texts, 'label': labels})
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to data directory
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)
    output_path = os.path.join(data_dir, 'full_dataset.csv')
    
    df.to_csv(output_path, index=False)
    
    print(f"\nSuccess! Mapped {len(df)} sentences to our 13 emoji categories.")
    print(f"Saved dataset to: {output_path}")

if __name__ == "__main__":
    main()
