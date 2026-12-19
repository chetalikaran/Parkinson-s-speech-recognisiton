"""Patient-facing demo.  python app/app.py            (real Whisper, needs internet once)
                         python app/app.py --offline  (tiny random model: UI/feedback-loop demo only)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, gradio as gr, numpy as np, librosa
from dsr import asr as A, data as D
from dsr.config import ASRConfig, FeedbackConfig, SAMPLE_RATE
from dsr.correction import LexiconCorrector
from dsr.pipeline import DSRPipeline

ap = argparse.ArgumentParser(); ap.add_argument("--offline", action="store_true")
ap.add_argument("--model", default="openai/whisper-small"); ap.add_argument("--adapter"); ap.add_argument("--lexicon")
ap.add_argument("--min_corrections", type=int, default=20); args, _ = ap.parse_known_args()

cfg = ASRConfig(base_model=args.model, strategy="lora")
model, proc = A.tiny_offline_whisper() if args.offline else A.load_whisper(args.model)
if args.adapter:
    from peft import PeftModel; model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
else: model = A.apply_strategy(model, cfg)
if args.lexicon: corr = LexiconCorrector.load(args.lexicon)
elif args.offline: corr = LexiconCorrector().fit_text(D.SYN_SENTENCES)
else: corr = LexiconCorrector()   # empty: passes text through until it learns from your corrections
pipe = DSRPipeline(model, proc, corr, cfg, FeedbackConfig(min_new_corrections=args.min_corrections), use_generate=not args.offline)


import time, html
GR6 = int(gr.__version__.split(".")[0]) >= 6
HIST_COLS = ["Time", "Raw ASR", "Corrected output", "Your correction", "Severity", "Status"]

def to_mono16k(a):
    sr, y = a; y = y.astype(np.float32)
    if y.ndim > 1: y = y.mean(1)
    if np.abs(y).max() > 1: y /= 32768.0
    return librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE) if sr != SAMPLE_RATE else y

def band(si):
    return ("n/a", "#6b7280") if si is None else ("Mild", "#22c55e") if si < 0.33 else ("Moderate", "#f59e0b") if si < 0.66 else ("Severe", "#ef4444")

def meter_html(si):
    label, color = band(si); pos = 0 if si is None else int(si * 100)
    return f"""<div class="card"><div class="ttl">Severity meter</div>
    <div class="track"><div class="marker" style="left:{pos}%"></div></div>
    <div class="scale"><span>Mild</span><span>Moderate</span><span>Severe</span></div>
    <div class="val" style="color:{color}">{label}{'' if si is None else f' &middot; {si:.2f}'}</div>
    <div class="note">Research proxy from loudness, pitch variation, jitter, shimmer and pauses. Not a clinical score.</div></div>"""

def stats_html(history):
    w = pipe.monitor.rolling_wer
    cells = [("Utterances", len(history)), ("Pending corrections", len(pipe.store.pending())),
             ("Rolling WER", "–" if w is None else f"{w:.2f}"), ("Re-adaptations", len(pipe.manager.history))]
    return '<div class="stats">' + "".join(f'<div class="card stat"><div class="ttl">{k}</div><div class="big">{v}</div></div>' for k, v in cells) + "</div>"

def table(history):
    return [[r[c] for c in HIST_COLS] for r in history[::-1]]

def recognise(audio, history):
    history = list(history or [])
    if audio is None:
        gr.Warning("No audio yet. Record with the mic or upload a file first.")
        return "", "", meter_html(None), stats_html(history), None, table(history), history
    gr.Info("Recognising your speech...")
    y = to_mono16k(audio); res = pipe.recognise(y)
    if not res["raw"].strip():
        gr.Warning("Nothing was recognised. Try speaking closer to the mic, or use a real model (not --offline).")
    sev = band(res["severity_index"])[0]
    history.append({"Time": time.strftime("%H:%M:%S"), "Raw ASR": res["raw"] or "(empty)", "Corrected output": res["corrected"] or "(empty)",
                    "Your correction": "–", "Severity": sev, "Status": "Awaiting feedback"})
    state = dict(audio=y, res=res, idx=len(history) - 1)
    return res["raw"], res["corrected"], meter_html(res["severity_index"]), stats_html(history), state, table(history), history

def submit(state, text, history):
    history = list(history or [])
    if state is None:
        gr.Warning("Recognise something first, then correct it."); return "", state, stats_html(history), table(history), history
    if not text.strip():
        gr.Warning("Type what you actually said before saving."); return text, state, stats_html(history), table(history), history
    pipe.submit_correction(state["audio"], state["res"], text)
    history[state["idx"]]["Your correction"] = text.strip(); history[state["idx"]]["Status"] = "Saved"
    gr.Info(f"Correction saved. {len(pipe.store.pending())} pending.")
    if pipe.manager.should_adapt():
        gr.Info("Enough corrections collected. Re-adapting the model to your voice...")
        info = pipe.maybe_adapt()
        if info:
            gr.Info(f"Model re-adapted on {info['n_new']} new corrections.")
            for r in history:
                if r["Status"] == "Saved": r["Status"] = "Used for adaptation"
    return "", state, stats_html(history), table(history), history

def clear(history):
    gr.Info("History cleared (saved corrections on disk are kept).")
    return None, "", "", meter_html(None), stats_html([]), [], None, []

CSS = """
.card{background:#1e1f24;border:1px solid #33353d;border-radius:12px;padding:16px;margin-bottom:8px}
.ttl{font-size:13px;letter-spacing:1px;text-transform:uppercase;color:#9aa0ac;margin-bottom:8px}
.track{position:relative;height:16px;border-radius:8px;background:linear-gradient(90deg,#22c55e,#f59e0b,#ef4444)}
.marker{position:absolute;top:-5px;width:6px;height:26px;border-radius:3px;background:#fff;box-shadow:0 0 6px #000;transition:left .6s ease}
.scale{display:flex;justify-content:space-between;font-size:12px;color:#9aa0ac;margin-top:6px}
.val{font-size:26px;font-weight:700;margin-top:10px}.note{font-size:12px;color:#7d8391;margin-top:6px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.stat{text-align:center;margin:0}
.big{font-size:30px;font-weight:700;color:#f97316}
@media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}}
"""
FORCE_DARK = "() => { document.body.classList.add('dark'); }"
theme = gr.themes.Default(primary_hue="orange")

with gr.Blocks(title="Adaptive Dysarthric Speech Recognition", **({} if GR6 else dict(theme=theme, css=CSS, js=FORCE_DARK))) as demo:
    gr.Markdown("# Adaptive Speech Assistant for Parkinson's patients\nSpeak, review the text, and correct mistakes. Your corrections help the model adapt to your voice over time.")
    history = gr.State([]); state = gr.State(None)
    stats = gr.HTML(stats_html([]))
    with gr.Row():
        with gr.Column(scale=3):
            mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak")
            with gr.Row():
                btn = gr.Button("Recognise", variant="primary"); clr = gr.Button("Clear history")
            raw = gr.Textbox(label="Raw ASR output", interactive=False)
            fin = gr.Textbox(label="Corrected output (shown to you)", interactive=False)
            fix = gr.Textbox(label="What did you actually say? (type the correct text)")
            save = gr.Button("Save correction", variant="secondary")
        with gr.Column(scale=2):
            meter = gr.HTML(meter_html(None))
            gr.Markdown("**Tip:** recording stops → recognition runs automatically. After a few saved corrections the model re-adapts.")
    gr.Markdown("### History")
    hist_tbl = gr.Dataframe(headers=HIST_COLS, value=[], interactive=False, wrap=True)

    outs = [raw, fin, meter, stats, state, hist_tbl, history]
    btn.click(recognise, [mic, history], outs)
    mic.stop_recording(recognise, [mic, history], outs)
    mic.upload(recognise, [mic, history], outs)
    save.click(submit, [state, fix, history], [fix, state, stats, hist_tbl, history])
    fix.submit(submit, [state, fix, history], [fix, state, stats, hist_tbl, history])
    clr.click(clear, [history], [mic, raw, fin, meter, stats, hist_tbl, state, history])
    demo.load(None, None, None, js=FORCE_DARK)

if __name__ == "__main__":
    demo.launch(**(dict(theme=theme, css=CSS, js=FORCE_DARK) if GR6 else {}))