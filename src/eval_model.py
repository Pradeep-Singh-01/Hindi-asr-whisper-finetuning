import pandas as pd
import librosa
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/processed/dataset.csv")

# optional (fast testing)
# df = df.head(20)

# =========================
# LOAD MODELS
# =========================
processor = WhisperProcessor.from_pretrained("openai/whisper-small")

# baseline model
baseline_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# fine-tuned model
finetuned_model = WhisperForConditionalGeneration.from_pretrained("models/whisper-small-hi")

# =========================
# LOAD WER METRIC
# =========================
wer_metric = evaluate.load("wer")

# =========================
# FUNCTION FOR PREDICTION
# =========================
def transcribe(model, audio_path):
    audio, sr = librosa.load(audio_path, sr=16000)

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")

    predicted_ids = model.generate(inputs.input_features)

    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    return transcription

# =========================
# EVALUATION
# =========================
references = []
baseline_preds = []
finetuned_preds = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    audio_path = row["audio_path"]
    reference = row["text"]

    try:
        base_pred = transcribe(baseline_model, audio_path)
        fine_pred = transcribe(finetuned_model, audio_path)

        references.append(reference)
        baseline_preds.append(base_pred)
        finetuned_preds.append(fine_pred)

    except:
        continue

# =========================
# CALCULATE WER
# =========================
baseline_wer = wer_metric.compute(predictions=baseline_preds, references=references)
finetuned_wer = wer_metric.compute(predictions=finetuned_preds, references=references)

# =========================
# PRINT RESULTS
# =========================
print("\n===== WER RESULTS =====")
print(f"Baseline Whisper-small WER: {baseline_wer:.4f}")
print(f"Fine-tuned Model WER: {finetuned_wer:.4f}")

# =========================
# SAVE RESULTS
# =========================
results_df = pd.DataFrame({
    "reference": references,
    "baseline_pred": baseline_preds,
    "finetuned_pred": finetuned_preds
})

results_df.to_csv("outputs/predictions/results.csv", index=False)

print("\n✅ Results saved to outputs/predictions/results.csv")