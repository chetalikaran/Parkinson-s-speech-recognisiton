# SpeechCare AI – Parkinson's Dysarthric Speech Recognition System

An adaptive AI-powered speech recognition and correction system designed to improve the transcription of dysarthric speech, particularly for individuals affected by Parkinson's disease.

SpeechCare AI combines Automatic Speech Recognition (ASR), Natural Language Processing (NLP), and adaptive correction techniques to make speech transcription more accessible and understandable.

## Overview

People with Parkinson's disease may experience dysarthria, a motor speech disorder that affects speech clarity, pronunciation, and articulation. Conventional speech recognition systems can struggle with these speech patterns, resulting in inaccurate transcriptions.

SpeechCare AI aims to address this challenge through an integrated pipeline that recognizes speech, identifies transcription errors, and improves the resulting text using language-based correction.

## Key Features

- **Dysarthric Speech Recognition:** Uses Whisper-based Automatic Speech Recognition.
- **AI-Powered Text Correction:** Uses FLAN-T5 with LoRA-based adaptation for transcription correction.
- **Lexicon-Based Correction:** Applies domain-specific vocabulary correction.
- **Adaptive Learning:** Supports incorporating user corrections into the improvement workflow.
- **Interactive Interface:** Provides a Gradio-based interface for speech processing.
- **Speech Analytics:** Organizes recognition and correction information for analysis.
- **Session History:** Supports reviewing previous speech-processing sessions.
- **Caregiver Support:** Includes caregiver-oriented patient and session management.

## System Architecture

```text
        Input Audio
             |
             v
    Audio Preprocessing
             |
             v
    Whisper-based ASR
             |
             v
   Initial Transcription
             |
             v
      NLP Correction
             |
       +-----+-----+
       |           |
       v           v
    FLAN-T5     Lexicon
     + LoRA    Correction
       |           |
       +-----+-----+
             |
             v
   Corrected Transcription
             |
             v
   User Feedback & Review
             |
             v
      Adaptive Learning
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | OpenAI Whisper |
| NLP Correction | FLAN-T5 |
| Model Adaptation | LoRA |
| Speech Processing | Audio Processing Pipeline |
| Interface | Gradio 6.33.1 |
| Database | SQLite |
| Testing | Pytest |

## Project Structure

```text
dysarthria_asr/
│
├── app/
│   └── app.py
│
├── dsr/
│   └── correction.py
│
├── caregiver_db/
│
├── data/
│
├── tests/
│
├── requirements.txt
│
└── README.md
```

*Note: Update this structure if your final repository contains additional or differently named modules.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/chetalikaran/Parkinson-s-speech-recognisiton.git
```

### 2. Navigate to the Project

```bash
cd Parkinson-s-speech-recognisiton
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

For offline demonstration mode:

```bash
python app/app.py --offline
```

For the real Whisper-based recognition pipeline:

```bash
python app/app.py
```

The application will launch locally using Gradio.

## Testing

Run the test suite:

```bash
pytest -q tests
```

The project has previously passed 11 tests during development.

## Application Modules

- **Dashboard:** Overview of the application and patient sessions.
- **Speech Studio:** Audio input and speech recognition.
- **Correction Center:** NLP-based transcription correction.
- **Speech Analytics:** Speech-processing insights.
- **Adaptive Learning:** Feedback-based improvement workflow.
- **Session History:** Previous processing sessions.
- **Caregiver Management:** Patient and caregiver-oriented session organization.

## Project Objectives

1. Improve transcription quality for dysarthric speech.
2. Integrate speech recognition with NLP-based correction.
3. Explore lightweight model adaptation techniques.
4. Incorporate user feedback into the correction workflow.
5. Develop an accessible interface for speech interaction and review.

## Future Enhancements

- Fine-tuning and evaluation on larger dysarthric speech datasets.
- Improved speaker-specific adaptation.
- Advanced speech-quality and transcription evaluation metrics.
- More robust real-time speech processing.
- Expanded multilingual support.
- Further optimization of ASR and NLP models.

## Important Disclaimer

SpeechCare AI is an academic research and development project. It is intended for experimentation and assistive technology research. It is not a clinically validated diagnostic tool and should not be used to diagnose Parkinson's disease or assess disease severity.

## Contributors

- **Chetali Karan** – AI/ML Development, NLP Correction Pipeline and Application Integration
- **Alok Sakunde** – Speech Recognition and ASR Pipeline
- **Nikita Lanke** – Feature Extraction and Feedback Components

## License

This project is intended for academic and research purposes. Add an appropriate open-source license before permitting reuse or redistribution.

---

**Developed as a B.Tech Final-Year Project**

*Building more accessible speech technology through Artificial Intelligence and Natural Language Processing.*