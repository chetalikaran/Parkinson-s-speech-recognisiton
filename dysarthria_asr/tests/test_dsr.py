import numpy as np, pytest, torch
from dsr import asr as A, data as D
from dsr.config import ASRConfig, FeedbackConfig
from dsr.correction import LexiconCorrector
from dsr.evaluate import evaluate, wer, SemanticScorer, intent_f1
from dsr.features import preprocess, prosodic_features, estimate_severity_index
from dsr.feedback import CorrectionStore, DriftMonitor, AdaptationManager

def test_synthetic_audio_severity_effects():
    mild, severe = D.synth_audio("open the door", "mild", 1), D.synth_audio("open the door", "severe", 1)
    assert len(severe) > len(mild) and np.abs(severe).max() < np.abs(mild).max()

def test_features():
    f = prosodic_features(preprocess(D.synth_audio("help me please", "moderate", 0)))
    assert f["duration"] > 0.5 and 0 <= estimate_severity_index(f) <= 1

def test_severity_map():
    assert D.severity_from_intelligibility(90) == "mild" and D.severity_from_intelligibility(5) == "severe"

@pytest.mark.parametrize("strategy,expect_fewer", [("full", False), ("lora", True), ("adalora", True), ("layer_lora", True)])
def test_strategies_train_and_decode(strategy, expect_fewer):
    model, proc = A.tiny_offline_whisper()
    total = A.count_params(model)[1]
    cfg = ASRConfig(strategy=strategy, lora_r=8, lora_alpha=16, batch_size=4, epochs=2, adapt_layers=(1,), lr=5e-3)
    model = A.apply_strategy(model, cfg)
    tr, tot = A.count_params(model)
    assert (tr < 0.5 * tot) == expect_fewer
    rows = D.make_synthetic_rows(8, "mild", 0)
    hist = A.train(model, proc, rows, cfg, log=lambda *_: None)
    assert np.isfinite(hist).all()
    out = A.transcribe(model, proc, [D.get_audio(rows[0])], use_generate=False, max_len=6)
    assert isinstance(out[0], str)

def test_lexicon_corrector_learns():
    c = LexiconCorrector().fit_text(D.SYN_SENTENCES)
    assert c.correct("i need some wader") == "i need some water"
    c.fit_pairs([("pleez cal my dotter", "please call my daughter")])
    assert c.correct("pleez cal my dotter") == "please call my daughter"

def test_metrics():
    r = evaluate(["open the door", "help me"], ["open the dor", "help"], ["mild", "severe"], SemanticScorer())
    assert r["overall"]["wer"] > 0 and set(r["by_severity"]) == {"mild", "severe"}
    assert intent_f1(["open the door"], ["open door"]) == 1.0

def test_feedback_loop(tmp_path):
    fb = FeedbackConfig(store_path=str(tmp_path / "c.jsonl"), min_new_corrections=3, adapt_epochs=1)
    store, mon = CorrectionStore(fb), DriftMonitor(window=4, threshold=0.1)
    mgr = AdaptationManager(fb, store, mon)
    model, proc = A.tiny_offline_whisper(); cfg = ASRConfig(strategy="lora", lora_r=4, batch_size=2)
    model = A.apply_strategy(model, cfg); corr = LexiconCorrector().fit_text(D.SYN_SENTENCES)
    rows = D.make_synthetic_rows(3, "severe", 5)
    for r in rows:
        store.add(D.get_audio(r), "wrong", "wrong", r["text"], 0.5)
    assert mgr.should_adapt()
    info = mgr.adapt(model, proc, cfg, corr, replay_rows=D.make_synthetic_rows(4), log=lambda *_: None)
    assert info["n_new"] == 3 and not store.pending()
    assert CorrectionStore(fb).rows[0]["used"]

def test_drift_monitor():
    m = DriftMonitor(window=6, threshold=0.1)
    for _ in range(6): m.update("a b c", "a b c")
    m.set_baseline(); assert not m.drifted()
    for _ in range(6): m.update("a b c", "a x c")
    assert m.drifted()
