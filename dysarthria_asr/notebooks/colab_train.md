# Colab runbook (GPU: T4/A100)
Open a new Colab notebook, set Runtime > GPU, then run each block as a cell.

```python
!pip -q install -r requirements.txt opensmile praat-parselmouth
# upload/unzip this project, and mount Drive containing TORGO (and UA-Speech)
%cd /content/dysarthria_asr
```
```python
# 1. build manifests (TORGO shown; UA-Speech needs word_map + intelligibility JSON)
!python scripts/prepare_data.py torgo --root /content/drive/MyDrive/TORGO --out data/torgo.jsonl
```
```python
# 2. acoustic model: compare strategies (Week 5-6)
for s in ["full", "lora", "adalora", "layer_lora"]:
    !python scripts/train_asr.py --manifest data/torgo.jsonl --strategy $s --epochs 5 --out runs
```
```python
# 3. correction layer on the ASR errors (Week 7)
!python scripts/train_correction.py --manifest data/torgo.jsonl --strategy lora --kind t5 --out runs
!python scripts/train_correction.py --manifest data/torgo.jsonl --strategy lora --kind lexicon --out runs
```
```python
# 4. severity-stratified evaluation, raw vs corrected (Week 8)
!python scripts/evaluate.py --manifest data/torgo.jsonl --adapter runs/asr_lora --lexicon runs/lexicon.json
```
```python
# 5. research-gap experiments
!python scripts/experiment_datasize.py --manifest data/torgo.jsonl --sizes 10 25 50 100 200
!python scripts/experiment_drift.py --offline   # mechanism check; for real drift use patient data in a manifest
```
```python
# 6. demo with public share link
!python app/app.py --adapter runs/asr_lora --lexicon runs/lexicon.json
```
