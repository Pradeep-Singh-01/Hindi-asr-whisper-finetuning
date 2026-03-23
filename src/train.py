import pandas as pd
import librosa
import torch
from datasets import Dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/processed/dataset.csv")

# 🔥 Optional (fast run)
# df = df.head(20)

dataset = Dataset.from_pandas(df)

# =========================
# LOAD MODEL + PROCESSOR
# =========================
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# =========================
# PREPROCESS FUNCTION
# =========================
def prepare_data(batch):
    # load audio
    audio_array, sr = librosa.load(batch["audio_path"], sr=16000)

    # 🔥 limit audio length (30 sec max)
    max_length = 16000 * 30
    audio_array = audio_array[:max_length]

    inputs = processor(
        audio_array,
        sampling_rate=16000,
        return_tensors="pt"
    )

    batch["input_features"] = inputs.input_features[0]

    # 🔥 tokenize text with padding
    labels = processor.tokenizer(
        batch["text"],
        max_length=128,
        truncation=True,
        padding="max_length"
    ).input_ids

    batch["labels"] = labels

    return batch

dataset = dataset.map(prepare_data)

# =========================
# CUSTOM DATA COLLATOR
# =========================
@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):

        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt"
        )

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["input_ids"] == self.processor.tokenizer.pad_token_id,
            -100
        )

        batch["labels"] = labels

        return batch

data_collator = DataCollatorSpeechSeq2Seq(processor)

# =========================
# TRAINING CONFIG
# =========================
training_args = TrainingArguments(
    output_dir="models/whisper-small-hi",
    per_device_train_batch_size=1,   # CPU friendly
    num_train_epochs=1,              # fast demo
    logging_steps=1,
    save_steps=10,
    learning_rate=1e-5,
    fp16=False
)

# =========================
# TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)

# =========================
# TRAIN
# =========================
trainer.train()

# =========================
# SAVE MODEL
# =========================
model.save_pretrained("models/whisper-small-hi")
processor.save_pretrained("models/whisper-small-hi")

print("✅ Training complete!")