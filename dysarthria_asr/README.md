# Adaptive NLP-Based Dysarthric Speech Recognition for Parkinson's Patients

B.Tech CSE final-year project (Alok Sakunde, Chetali Karan, Nikita Lanke; guide Dr. Ajitkumar Pundge).

## Pipeline (Figure 1 of the report)
`audio -> preprocess/features -> fine-tuned Whisper -> NLP correction -> interface -> corrections -> re-adaptation`

| Package file | Stage | Owner |
|---|---|---|
| `dsr/data.py` | TORGO / UA-Speech manifests, severity bands, synthetic data | Alok |
| `dsr/asr.py` | Whisper: full / LoRA / AdaLoRA / layer-selective LoRA | Alok |
| `dsr/features.py` | Mel, pitch, jitter, shimmer, openSMILE, Praat | Nikita |
| `dsr/feedback.py` | Correction store, drift monitor, replay-based re-adaptation | Nikita |
| `dsr/correction.py` | FLAN-T5 + LoRA corrector and lightweight lexicon corrector | Chetali |
| `dsr/evaluate.py` | WER/CER, severity breakdown, semantic similarity, intent-F1 | Chetali |
| `app/app.py` | Gradio patient interface | all |

## Quick start
```bash
pip install -r requirements.txt
pytest -q tests                                   # 11 tests, CPU, no downloads
python app/app.py --offline                       # UI demo with a tiny random model
python scripts/experiment_drift.py --offline      # feedback-loop mechanics on synthetic data
```
Real runs (GPU, internet, TORGO/UA-Speech): see `notebooks/colab_train.md`.

## Honest scope notes
* `--offline` mode uses a random-init mini Whisper and synthetic tone "speech". It verifies the code paths
  only; its WER numbers are **not** results. Real results need real checkpoints, a GPU and the datasets
  (TORGO and UA-Speech are licensed and not bundled).
* `T5Corrector` and real-Whisper paths need Hugging Face downloads and were not executable in the
  build sandbox; `LexiconCorrector`, LoRA/AdaLoRA wiring, training loop, feedback loop and metrics are tested.
* Severity index in `features.py` is a research proxy, not a clinical score. UA-Speech severity comes from
  speaker intelligibility values you supply from the dataset documentation.


## Caregiver portal

The Gradio application now uses server-side caregiver authentication and a
SQLite database for caregiver accounts, patient profiles, speech sessions and
caregiver-confirmed corrections. Patient/session queries are scoped to the
authenticated caregiver. Audio is processed in memory and is not stored by the
caregiver portal. On the Gradio login screen, first-time caregivers enter a valid email and
a new password of at least 10 characters to create an account. Existing
caregivers sign in with their saved credentials. Email verification is not
configured in this local research prototype. An optional terminal account
creation command is also available:

```powershell
python app/app.py --register-caregiver
```

Then launch the app:

```powershell
python app/app.py --offline
```

Use `python app/app.py` for the real Whisper model path. The first model run may
download model weights. The database is stored at `data/speechcare.sqlite3` by
default; back it up securely and do not commit it to source control.

## MDVR-KCL experiment

MDVR-KCL does not contain paired transcripts for ASR supervision. A separate
participant-held-out Parkinson's-vs-healthy voice classification experiment is
provided:

```powershell
python -m pip install kaggle
kaggle datasets download -d nutansingh/mdvr-kcl-dataset -p data/mdvr_kcl --unzip
python scripts/train_mdvr_classifier.py --data data/mdvr_kcl --out runs/mdvr_kcl
```

See `notebooks/MDVR_KCL_TRAINING_GUIDE.md` for the Kaggle API setup, expected
filename convention, evaluation design and limitations. This classifier is
exploratory and is not a diagnostic tool. It is separate from Whisper ASR.

**Deployment caution:** this is a local research prototype. SQLite records are account-scoped but are not encrypted at rest. Use synthetic/demo data until a proper privacy review, encrypted storage, retention/deletion controls, secure deployment configuration and consent workflow are implemented. Do not expose this prototype publicly with identifiable patient data.
