# 🎙️ Hindi ASR Fine-Tuning using Whisper-small

This project was developed as part of the **Josh Talks AI/ML Engineer (Speech & Audio) Internship Assignment**.

It presents an end-to-end pipeline for **Automatic Speech Recognition (ASR)** including data preprocessing, model fine-tuning, evaluation, and error analysis.

---

## 🚀 Project Overview

We built a Hindi ASR system using **OpenAI Whisper-small** and evaluated it using **Word Error Rate (WER)**.

### 🔹 Key Components
- Data preprocessing pipeline  
- Whisper-small fine-tuning  
- WER-based evaluation  
- Error analysis & taxonomy  
- Post-processing improvements  

---

## 📂 Project Structure

```
JoshTalks-ASR/
│
├── data/
├── src/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── eval_model.py
│
├── outputs/
├── notebooks/
│   ├── error_analysis.ipynb
│
├── models/
└── README.md
```

---

## ⚙️ Setup

```bash
conda create -n asr_env python=3.10 -y
conda activate asr_env

pip install torch transformers datasets evaluate librosa soundfile tqdm
```

---

## 📊 Results

| Model                     | WER    |
|--------------------------|--------|
| Whisper-small (baseline) | 0.9899 |
| Fine-tuned Whisper-small | 0.9700 |

📌 The fine-tuned model shows a slight improvement over the baseline.

---

## 🔍 Error Analysis

### Major Observations
- Dominant error type: **Deletion (missing words)**  
- Model struggles with:
  - Function words  
  - Context understanding  
  - Long sentences  

### Example

| Reference         | Prediction     |
|------------------|----------------|
| मैं घर जा रहा हूँ | मैं जा रहा हूँ |

---

## 💡 Improvements Proposed

- Language model-based correction  
- Data augmentation (noise, accents)  
- Number normalization  
- Better token alignment  

---

## 🧠 Key Learnings

- Handling real-world noisy datasets  
- Resolving dependency issues (torchcodec, ffmpeg)  
- Building robust ASR pipelines  
- Importance of error analysis over raw metrics  

---

## 🏁 Conclusion

This project demonstrates a complete ASR pipeline and highlights the importance of:

- Robust preprocessing  
- Careful evaluation  
- Insightful error analysis  

---

## 👤 Author

**Pradeep**