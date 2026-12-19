# MDVR-KCL quick-start experiment

## What this dataset can train

MDVR-KCL is a small Parkinson's voice dataset with recordings from Parkinson's
participants and healthy controls. It is useful for an **exploratory PD-vs-HC
voice classification** experiment. It does not provide paired transcripts for
the utterances, so it cannot supervise Whisper ASR fine-tuning or directly
train the NLP correction layer.

The included script uses MFCC and acoustic/prosodic summary features with an
SVM. It holds out complete participants during evaluation to reduce speaker
leakage. With only a few dozen participants, results are exploratory and have
high uncertainty. It is not a medical diagnostic model.

## 1. Download the Kaggle dataset

Install Kaggle's command-line client in your project environment:

```powershell
python -m pip install kaggle
```

Create a Kaggle API token from your Kaggle account settings and place
`kaggle.json` at:

```text
%USERPROFILE%\.kaggle\kaggle.json
```

Keep that token private; do not upload it to GitHub or include it in a ZIP.

From the project root:

```powershell
New-Item -ItemType Directory -Force data\mdvr_kcl
kaggle datasets download -d nutansingh/mdvr-kcl-dataset -p data\mdvr_kcl --unzip
```

The project ZIP supplied for the code review did **not** contain the MDVR-KCL
WAV recordings. The download step is therefore required before training.

## 2. Install the classifier dependencies

```powershell
pip install scikit-learn joblib
```

The existing project requirements include NumPy, librosa and soundfile.

## 3. Train and evaluate

Run from the project root:

```powershell
python scripts\train_mdvr_classifier.py --data data\mdvr_kcl --out runs\mdvr_kcl
```

The script expects WAV filenames in the MDVR-KCL form, for example
`ID01_pd_1_0_0.wav` and `ID02_hc_1_0_0.wav`. It reports an explicit error if
the downloaded Kaggle copy uses a different naming scheme.

Outputs:

- `runs/mdvr_kcl/mdvr_voice_classifier.joblib`
- `runs/mdvr_kcl/metrics.json`
- `runs/mdvr_kcl/test_predictions.json`

The split is grouped by participant ID, not by audio file. Review the
participant lists and class metrics in `metrics.json`; do not report accuracy
without the split details and dataset limitations.

## 4. How this relates to SpeechCare AI

The Whisper + NLP pipeline remains the speech-to-text component. The MDVR-KCL
classifier is a separate research experiment and is not connected to the
caregiver UI's severity proxy. The classifier output must not be used to
diagnose Parkinson's disease or infer a patient's clinical severity.

For a true dysarthric ASR fine-tuning experiment, use a dataset with paired
audio and verified transcripts (for example, an appropriately licensed
dysarthric speech corpus). Do not treat MDVR-KCL diagnosis labels as word
transcripts.

## Dataset citation and licence

Retain the original MDVR-KCL attribution and verify the licence shown on the Kaggle copy before redistributing derived files. The public MDVR-KCL record is described as CC BY 4.0 in the source catalogue; cite the original MDVR-KCL authors and record, not only the Kaggle uploader.
