import os
import pandas as pd
import librosa
from tqdm import tqdm

AUDIO_DIR = "data/audio"
TEXT_DIR = "data/transcripts"
OUTPUT_FILE = "data/processed/dataset.csv"

os.makedirs("data/processed", exist_ok=True)

def clean_text(text):
    # basic cleaning
    text = text.strip()
    text = text.replace("\n", " ")
    return text

def main():
    data = []

    audio_files = os.listdir(AUDIO_DIR)

    print("Total audio files:", len(audio_files))

    for file in tqdm(audio_files):
        if not file.endswith(".wav"):
            continue

        recording_id = file.replace(".wav", "")

        audio_path = os.path.join(AUDIO_DIR, file)
        text_path = os.path.join(TEXT_DIR, f"{recording_id}.txt")

        # skip if transcript missing
        if not os.path.exists(text_path):
            continue

        # load text
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()

        text = clean_text(text)

        # load audio (to get duration)
        try:
            audio, sr = librosa.load(audio_path, sr=16000)
            duration = len(audio) / sr
        except:
            continue

        # filter short audio
        if duration < 1:
            continue

        data.append({
            "audio_path": audio_path,
            "text": text,
            "duration": duration
        })

    df = pd.DataFrame(data)

    print("Final dataset size:", len(df))

    df.to_csv(OUTPUT_FILE, index=False)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()