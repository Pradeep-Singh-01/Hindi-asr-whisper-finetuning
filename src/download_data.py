import pandas as pd
import requests
import os
from tqdm import tqdm

# create folders
os.makedirs("data/audio", exist_ok=True)
os.makedirs("data/transcripts", exist_ok=True)

def download_audio(url, save_path):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(r.content)
            return True
        else:
            print(f"❌ Audio failed: {url}")
            return False
    except Exception as e:
        print(f"❌ Audio error: {e}")
        return False

def download_transcription(url):
    try:
        r = requests.get(url, timeout=10)

        if r.status_code != 200:
            print(f"❌ Transcription failed: {url}")
            return None

        data = r.json()

        # 🔥 CASE 1: list format
        if isinstance(data, list):
            texts = [item.get("text", "") for item in data if "text" in item]
            return " ".join(texts)

        # 🔥 CASE 2: dict format
        elif isinstance(data, dict):
            return data.get("text", "")

        else:
            print(f"❌ Unknown format: {url}")
            return None

    except Exception as e:
        print(f"❌ JSON error: {e}")
        return None

def main():
    df = pd.read_csv("data/raw/data.csv")

    print("Total rows:", len(df))

    # DEBUG (first 5 rows)
    # df = df.head(5)

    for _, row in tqdm(df.iterrows(), total=len(df)):

        old_audio_url = row["rec_url_gcp"]
        recording_id = row["recording_id"]

        # 🔥 extract folder id
        folder_id = old_audio_url.split("/")[-2]

        # 🔥 new URLs
        audio_url = f"https://storage.googleapis.com/upload_goai/{folder_id}/{recording_id}_audio.wav"
        trans_url = f"https://storage.googleapis.com/upload_goai/{folder_id}/{recording_id}_transcription.json"

        audio_path = f"data/audio/{recording_id}.wav"
        text_path = f"data/transcripts/{recording_id}.txt"

        # download audio
        success = download_audio(audio_url, audio_path)
        if not success:
            continue

        # download transcription
        text = download_transcription(trans_url)
        if text is None:
            continue

        with open(text_path, "w", encoding="utf-8") as f:
            f.write(text)

if __name__ == "__main__":
    main()