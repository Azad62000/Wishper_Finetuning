# Whisper Hindi ASR Fine-tuning & Post-Processing Pipeline

This repository contains a comprehensive suite of tools and research for fine-tuning OpenAI's Whisper model on Hindi speech data and building a robust post-processing pipeline. The project is structured into four main components addressing various challenges in ASR (Automatic Speech Recognition) for Hindi.

## 🚀 Project Overview

The project aims to improve the accuracy and usability of Hindi ASR through:
1.  **Fine-tuning:** Optimizing Whisper-Small for Hindi conversational data.
2.  **Cleanup Pipeline:** Normalizing numbers and detecting code-switched English words.
3.  **Spelling Verification:** Automating the detection of spelling errors in large-scale transcriptions.
4.  **Fair Evaluation:** Using Lattice-based WER to handle valid linguistic variations and reference errors.

---

## 📁 Project Structure

```text
.
├── notebooks/              # Step-by-step walkthroughs for each task
│   ├── Q1_whisper_finetuning.ipynb
│   ├── Q2_cleanup_pipeline.ipynb
│   ├── Q3_spelling_verification.ipynb
│   └── Q4_lattice_evaluation.ipynb
├── src/                    # Core modular logic
│   ├── whisper_trainer.py      # Fine-tuning logic with VRAM optimizations
│   ├── number_normalizer.py    # Hindi spoken number to digit converter
│   ├── english_detector.py     # Devanagari-script English word detector
│   ├── spelling_checker.py     # Multi-layer spelling verification
│   └── lattice_builder.py      # Alignment and Lattice-WER computation
├── results/                # Output metrics and analysis files
├── FT Data - data.csv      # Training metadata
└── requirements.txt        # Project dependencies
```

---

## 🛠️ Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd wispher-finetuning
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **GPU Requirements:**
    Fine-tuning requires an NVIDIA GPU (recommended 16GB+ VRAM). The code includes optimizations like gradient checkpointing and `bf16` support for newer architectures.

---

## 🧪 Modules & Methodology

### 1. Whisper Fine-tuning ([whisper_trainer.py](src/whisper_trainer.py))
- **Strategy:** Fine-tuned `openai/whisper-small` using ~10 hours of Hindi conversational data.
- **Optimizations:** 
    - Gradient Checkpointing to reduce VRAM usage.
    - Encoder freezing in the first epoch to stabilize training.
    - Automatic `bf16`/`tf32` detection.
- **Evaluation:** Baseline vs. Fine-tuned WER reported on FLEURS test set.

### 2. Cleanup Pipeline ([number_normalizer.py](src/number_normalizer.py) & [english_detector.py](src/english_detector.py))
- **Number Normalization:** Converts spoken words (e.g., "तीन सौ चौवन") to digits ("354") while preserving idiomatic phrases (e.g., "दो-चार बातें").
- **English Detection:** Identifies English words transcribed in Devanagari script (e.g., "इंटरव्यू" → "[EN]इंटरव्यू[/EN]") using a combination of dictionary lookups and linguistic signals.

### 3. Spelling Verification ([spelling_checker.py](src/spelling_checker.py))
- **Approach:** A multi-layered verification system:
    1.  **Structural Check:** Validates Devanagari Unicode sequences.
    2.  **Dictionary Layer:** Checks against a curated high-frequency Hindi vocabulary.
    3.  **Phonetic/Signal Layer:** Scores confidence based on word length and common error patterns.
- **Confidence Scoring:** High, Medium, and Low buckets to prioritize human re-transcription.

### 4. Lattice Evaluation ([lattice_builder.py](src/lattice_builder.py))
- **Concept:** Moves beyond rigid string matching. Constructs a lattice of valid alternatives (synonyms, variations, digit vs. word) from multiple ASR outputs.
- **Fairness:** Computes "Lattice-WER" which avoids penalizing models for valid variations or incorrect human references.

---

## 📊 Results Summary

Results are stored in the `results/` directory:
- `wer_results.csv`: Comparison of baseline vs fine-tuned performance.
- `error_analysis.csv`: Detailed taxonomy of remaining errors.
- `q3_spelling_results.csv`: Classification of 177k unique words.
- `q4_lattice_wer_results.csv`: Updated WER metrics using lattice alignment.

---

## 💡 Key Insights
- **Fine-tuning** significantly reduces WER on domain-specific Hindi conversations.
- **Lattice evaluation** revealed that ~15% of "errors" were actually valid variations or minor reference inconsistencies.
- **Spelling verification** can reduce human review workload by ~70% by focusing only on low-confidence segments.

---

## 🚀 Future Roadmap & Improvement Ideas

To further enhance the Hindi ASR and post-processing pipeline, the following improvements are suggested:

### 1. **Model Optimization & Efficiency**
- **Flash Attention 2:** Integrate `Flash-Attention-2` for 2-3x faster training and inference on Ampere+ GPUs.
- **Quantization (bitsandbytes):** Implement 4-bit/8-bit quantization for deployment on resource-constrained environments.
- **CTranslate2:** Use `CTranslate2` for high-performance inference of the fine-tuned Whisper model.

### 2. **Advanced Post-Processing**
- **Transformer-based Spelling Correction:** Replace the heuristic spelling checker with a sequence-to-sequence model (like T5) trained on synthetic Hindi spelling error data.
- **Context-Aware Number Normalization:** Use a small BERT-based classifier to distinguish between literal numbers and idiomatic usage with higher accuracy.
- **Hinglish BERT:** Integrate a code-switched BERT model for more accurate English word detection in complex sentences.

### 3. **Lattice & Evaluation Enhancements**
- **WFST Integration:** Use Weighted Finite State Transducers (WFST) for more mathematically robust lattice alignment and scoring.
- **Speaker-Diarization:** Integrate `pyannote-audio` to handle multi-speaker conversations before ASR processing.

### 4. **Data Strategy**
- **Active Learning Loop:** Automatically flag "low confidence" transcriptions from the spelling checker and feed them back to human annotators to build a high-quality "gold" dataset for the next iteration of fine-tuning.
- **Synthetic Data Generation:** Use Text-to-Speech (TTS) to generate high-quality synthetic Hindi audio with specific spelling variations to train more robust spelling correction models.

---
*Created as part of the AI Researcher Intern Assignment for Josh Talks.*
