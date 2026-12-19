
"""
SpeechCare AI
Adaptive NLP-Based Dysarthric Speech Recognition for Parkinson's Patients

Run:
    python app/app.py
    python app/app.py --offline

Offline mode validates the interface and feedback workflow only.
It does NOT provide real speech recognition accuracy.
"""

import sys
import os
import argparse
import time
import html

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import gradio as gr
import numpy as np
import librosa

from dsr import asr as A
from dsr import data as D
from dsr.config import ASRConfig, FeedbackConfig, SAMPLE_RATE
from dsr.correction import LexiconCorrector
from dsr.pipeline import DSRPipeline


# ============================================================
# ARGUMENTS AND MODEL INITIALIZATION
# ============================================================

ap = argparse.ArgumentParser()

ap.add_argument("--offline", action="store_true")
ap.add_argument("--model", default="openai/whisper-small")
ap.add_argument("--adapter")
ap.add_argument("--lexicon")
ap.add_argument("--min_corrections", type=int, default=20)

args, _ = ap.parse_known_args()

cfg = ASRConfig(
    base_model=args.model,
    strategy="lora"
)

if args.offline:
    model, proc = A.tiny_offline_whisper()
else:
    model, proc = A.load_whisper(args.model)

if args.adapter:
    from peft import PeftModel

    model = PeftModel.from_pretrained(
        model,
        args.adapter,
        is_trainable=True
    )
else:
    model = A.apply_strategy(model, cfg)

if args.lexicon:
    corr = LexiconCorrector.load(args.lexicon)
elif args.offline:
    corr = LexiconCorrector().fit_text(D.SYN_SENTENCES)
else:
    corr = LexiconCorrector()

pipe = DSRPipeline(
    model,
    proc,
    corr,
    cfg,
    FeedbackConfig(
        min_new_corrections=args.min_corrections
    ),
    use_generate=not args.offline
)


# ============================================================
# CONSTANTS
# ============================================================

APP_NAME = "SpeechCare AI"

HIST_COLS = [
    "Time",
    "Raw ASR",
    "Corrected output",
    "Your correction",
    "Severity",
    "Status"
]

PAGES = [
    "Dashboard",
    "Speech Studio",
    "Correction Center",
    "Speech Analytics",
    "Adaptive Learning",
    "Session History",
    "About"
]


# ============================================================
# AUDIO PROCESSING
# ============================================================

def to_mono16k(audio):
    """Convert uploaded or recorded audio to mono 16 kHz."""

    if audio is None:
        return None

    sr, y = audio
    y = np.asarray(y, dtype=np.float32)

    if y.size == 0:
        raise ValueError("The audio recording is empty.")

    if y.ndim > 1:
        y = y.mean(axis=1)

    if np.max(np.abs(y)) > 1:
        y /= 32768.0

    if sr != SAMPLE_RATE:
        y = librosa.resample(
            y,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    return y.astype(np.float32)


# ============================================================
# SEVERITY DISPLAY
# ============================================================

def band(severity):

    if severity is None:
        return "Not available", "#94a3b8"

    if severity < 0.33:
        return "Mild", "#34d399"

    if severity < 0.66:
        return "Moderate", "#fbbf24"

    return "Severe", "#fb7185"


def meter_html(severity):

    label, color = band(severity)

    position = (
        0 if severity is None
        else max(0, min(100, int(severity * 100)))
    )

    score = (
        "Not available"
        if severity is None
        else f"{severity:.2f}"
    )

    return f"""
    <div class="panel">
        <div class="eyebrow">Speech analysis</div>
        <div class="panel-title">Severity research proxy</div>

        <div class="severity-track">
            <div class="severity-marker"
                 style="left:{position}%"></div>
        </div>

        <div class="severity-labels">
            <span>Mild</span>
            <span>Moderate</span>
            <span>Severe</span>
        </div>

        <div class="severity-value" style="color:{color}">
            {html.escape(label)}
        </div>

        <div class="muted">Index: {score}</div>

        <p class="small-note">
            Experimental research proxy based on acoustic features.
            It is not a validated clinical assessment or diagnosis.
        </p>
    </div>
    """


# ============================================================
# DASHBOARD STATISTICS
# ============================================================

def stats_html(history):

    history = history or []
    rolling_wer = pipe.monitor.rolling_wer

    stats = [
        ("Total sessions", len(history)),
        ("Pending feedback", len(pipe.store.pending())),
        (
            "Rolling WER",
            "N/A" if rolling_wer is None
            else f"{rolling_wer:.3f}"
        ),
        ("Adaptation runs", len(pipe.manager.history))
    ]

    cards = ""

    for label, value in stats:
        cards += f"""
        <div class="stat-card">
            <div class="eyebrow">{html.escape(label)}</div>
            <div class="stat-number">{html.escape(str(value))}</div>
        </div>
        """

    return f'<div class="stats-grid">{cards}</div>'


def history_table(history):

    return [
        [row.get(column, "") for column in HIST_COLS]
        for row in reversed(history or [])
    ]


def recent_activity_html(history):

    history = (history or [])[-5:][::-1]

    if not history:
        return """
        <div class="empty-state">
            <div class="empty-icon">◷</div>
            <div>No sessions yet</div>
            <p>Your recent transcriptions will appear here.</p>
        </div>
        """

    content = ""

    for item in history:
        content += f"""
        <div class="activity-row">
            <div>
                <div class="activity-main">
                    {html.escape(item.get("Corrected output", "—"))}
                </div>
                <div class="activity-sub">
                    {html.escape(item.get("Time", ""))}
                    · {html.escape(item.get("Severity", "N/A"))}
                </div>
            </div>
            <span class="activity-status">
                {html.escape(item.get("Status", ""))}
            </span>
        </div>
        """

    return f'<div class="activity-list">{content}</div>'


# ============================================================
# NAVIGATION
# ============================================================

def navigate(page):

    return [
        gr.update(visible=page == "Dashboard"),
        gr.update(visible=page == "Speech Studio"),
        gr.update(visible=page == "Correction Center"),
        gr.update(visible=page == "Speech Analytics"),
        gr.update(visible=page == "Adaptive Learning"),
        gr.update(visible=page == "Session History"),
        gr.update(visible=page == "About")
    ]


# ============================================================
# RECOGNITION
# ============================================================

def recognise(audio, history):

    history = list(history or [])

    if audio is None:
        gr.Warning(
            "Please record your speech or upload an audio file."
        )

        return (
            "", "", meter_html(None),
            stats_html(history), None,
            history_table(history), history,
            recent_activity_html(history),
            learning_html(),
            adaptation_history_html()
        )

    try:
        gr.Info("Processing your speech...")

        y = to_mono16k(audio)
        result = pipe.recognise(y)

        if not result["raw"].strip():
            gr.Warning(
                "No speech was recognised. Try another recording."
            )

        severity = band(result["severity_index"])[0]

        entry = {
            "Time": time.strftime("%H:%M:%S"),
            "Raw ASR": result["raw"] or "(empty)",
            "Corrected output": result["corrected"] or "(empty)",
            "Your correction": "—",
            "Severity": severity,
            "Status": "Awaiting feedback"
        }

        history.append(entry)

        state = {
            "audio": y,
            "res": result,
            "idx": len(history) - 1
        }

        gr.Info("Recognition completed.")

        return (
            result["raw"],
            result["corrected"],
            meter_html(result["severity_index"]),
            stats_html(history),
            state,
            history_table(history),
            history,
            recent_activity_html(history),
            learning_html(),
            adaptation_history_html()
        )

    except Exception as error:
        raise gr.Error(
            f"Recognition failed: {str(error)}"
        )


# ============================================================
# LEARNING DASHBOARD
# ============================================================

def learning_html():

    pending = len(pipe.store.pending())
    adaptations = len(pipe.manager.history)

    return f"""
    <div class="stats-grid">
        <div class="stat-card">
            <div class="eyebrow">Pending corrections</div>
            <div class="stat-number">{pending}</div>
        </div>

        <div class="stat-card">
            <div class="eyebrow">Adaptation runs</div>
            <div class="stat-number">{adaptations}</div>
        </div>
    </div>

    <div class="panel">
        <div class="panel-title">Feedback-based learning</div>
        <p class="muted">
            User corrections are stored and can be used by the
            replay-based adaptation mechanism when the configured
            threshold is reached.
        </p>
        <p class="small-note">
            Adaptation is not evidence of improved clinical accuracy.
            Validate model performance using held-out real speech data.
        </p>
    </div>
    """


def adaptation_history_html():

    records = pipe.manager.history

    if not records:
        return """
        <div class="empty-state">
            No adaptation runs have been recorded yet.
        </div>
        """

    output = ""

    for record in reversed(records):
        output += f"""
        <div class="activity-row">
            <div class="activity-main">
                {html.escape(str(record))}
            </div>
        </div>
        """

    return f'<div class="activity-list">{output}</div>'


# ============================================================
# CORRECTION AND ADAPTATION
# ============================================================

def submit_correction(state, corrected_text, history):

    history = list(history or [])

    if state is None:
        gr.Warning("Recognise an audio recording first.")

        return (
            corrected_text, stats_html(history),
            history_table(history), history,
            recent_activity_html(history),
            learning_html(), adaptation_history_html()
        )

    if not corrected_text or not corrected_text.strip():
        gr.Warning("Enter the correct transcription first.")

        return (
            corrected_text, stats_html(history),
            history_table(history), history,
            recent_activity_html(history),
            learning_html(), adaptation_history_html()
        )

    try:

        corrected_text = corrected_text.strip()

        pipe.submit_correction(
            state["audio"],
            state["res"],
            corrected_text
        )

        index = state["idx"]

        history[index]["Your correction"] = corrected_text
        history[index]["Status"] = "Saved"

        gr.Info(
            f"Correction saved. "
            f"{len(pipe.store.pending())} pending."
        )

        if pipe.manager.should_adapt():

            gr.Info(
                "Correction threshold reached. "
                "Starting model re-adaptation..."
            )

            info = pipe.maybe_adapt()

            if info:

                gr.Info(
                    f"Adaptation completed using "
                    f"{info['n_new']} new corrections."
                )

                for row in history:
                    if row["Status"] == "Saved":
                        row["Status"] = "Used for adaptation"

        return (
            "",
            stats_html(history),
            history_table(history),
            history,
            recent_activity_html(history),
            learning_html(),
            adaptation_history_html()
        )

    except Exception as error:
        raise gr.Error(
            f"Could not save correction: {str(error)}"
        )


# ============================================================
# CLEAR SESSION HISTORY
# ============================================================

def clear_history():

    gr.Info(
        "Session history cleared. Saved corrections on disk are retained."
    )

    return (
        None,
        "",
        "",
        "",
        meter_html(None),
        stats_html([]),
        [],
        None,
        [],
        recent_activity_html([]),
        learning_html(),
        adaptation_history_html()
    )


# ============================================================
# CUSTOM CSS
# ============================================================

CSS = r"""
:root {
    --bg: #101114;
    --surface: #191a1f;
    --surface2: #202127;
    --border: #30323a;
    --gold: #e7b84b;
    --gold-light: #f6d77c;
    --text: #f2f0eb;
    --muted: #999ba6;
}

body, .gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
}

.gradio-container {
    max-width: 1500px !important;
    font-family: Inter, ui-sans-serif, system-ui, sans-serif !important;
}

footer {
    display: none !important;
}

#app-header {
    border-bottom: 1px solid var(--border);
    padding: 8px 0 18px;
    margin-bottom: 18px;
}

.brand {
    color: var(--gold);
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
}

.brand-sub {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.page-heading {
    font-size: 30px;
    font-weight: 750;
    letter-spacing: -1px;
    color: var(--text);
    margin-bottom: 4px;
}

.page-description {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 22px;
}

#sidebar {
    background: #17181d;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px;
    min-width: 205px;
}

#sidebar .eyebrow {
    margin: 12px 0;
}

#sidebar label {
    border-radius: 9px !important;
    margin-bottom: 5px !important;
    color: var(--text) !important;
}

#sidebar label:has(input:checked) {
    background: #38301f !important;
    border: 1px solid #705a2d !important;
}

.panel, .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 19px;
    margin-bottom: 12px;
}

.panel-title {
    color: var(--text);
    font-size: 18px;
    font-weight: 700;
    margin: 4px 0 14px;
}

.eyebrow {
    color: var(--gold);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.muted, .small-note {
    color: var(--muted);
    line-height: 1.65;
}

.small-note {
    font-size: 11px;
    margin-top: 15px;
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 15px 0;
}

.stat-number {
    color: var(--gold-light);
    font-size: 30px;
    font-weight: 800;
    margin-top: 9px;
}

.severity-track {
    height: 12px;
    border-radius: 20px;
    background: linear-gradient(
        90deg, #34d399 0%, #fbbf24 50%, #fb7185 100%
    );
    position: relative;
    margin-top: 20px;
}

.severity-marker {
    position: absolute;
    top: -5px;
    width: 5px;
    height: 22px;
    border-radius: 4px;
    background: white;
    box-shadow: 0 0 8px #000;
}

.severity-labels {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    font-size: 11px;
    margin-top: 9px;
}

.severity-value {
    font-size: 25px;
    font-weight: 800;
    margin-top: 15px;
}

.activity-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    align-items: center;
    padding: 13px 2px;
    border-bottom: 1px solid var(--border);
}

.activity-main {
    color: var(--text);
    font-weight: 600;
    overflow-wrap: anywhere;
}

.activity-sub, .activity-status {
    color: var(--muted);
    font-size: 11px;
    margin-top: 5px;
}

.empty-state {
    padding: 30px 15px;
    text-align: center;
    color: var(--muted);
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: 12px;
}

.empty-icon {
    color: var(--gold);
    font-size: 28px;
    margin-bottom: 8px;
}

button.primary {
    background: var(--gold) !important;
    color: #191919 !important;
    border: none !important;
    font-weight: 800 !important;
}

button.secondary {
    border-color: var(--border) !important;
}

textarea, input, .wrap {
    border-color: var(--border) !important;
}

.block {
    border-radius: 12px !important;
}

@media(max-width: 850px) {
    .stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    #sidebar {
        min-width: 0;
    }

    .page-heading {
        font-size: 24px;
    }
}
"""


# ============================================================
# JAVASCRIPT
# ============================================================

FORCE_DARK = """
() => {
    document.body.classList.add('dark');
}
"""


# ============================================================
# GRADIO APPLICATION
# ============================================================

theme = gr.themes.Default(
    primary_hue="amber",
    secondary_hue="slate",
    neutral_hue="slate"
)

with gr.Blocks(
    title=APP_NAME,
    theme=theme,
    css=CSS,
    js=FORCE_DARK
) as demo:

    history = gr.State([])
    recognition_state = gr.State(None)

    # HEADER

    gr.HTML("""
    <div id="app-header">
        <div class="brand">✦ SpeechCare AI</div>
        <div class="brand-sub">
            Adaptive Dysarthric Speech Recognition
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        # SIDEBAR

        with gr.Column(
            scale=1,
            min_width=205,
            elem_id="sidebar"
        ):

            gr.HTML("""
            <div class="eyebrow">Workspace</div>
            """)

            navigation = gr.Radio(
                choices=PAGES,
                value="Dashboard",
                label="Navigation",
                show_label=False,
                container=False
            )

            gr.HTML("""
            <div class="panel" style="margin-top:22px">
                <div class="eyebrow">System status</div>
                <div style="font-size:15px;font-weight:700;margin-top:8px">
                    ● Application ready
                </div>
                <div class="small-note">
                    Offline demonstration mode is not clinically validated.
                </div>
            </div>
            """)

        # MAIN CONTENT

        with gr.Column(scale=5):

            # DASHBOARD

            with gr.Column(visible=True) as dashboard_page:

                gr.HTML("""
                <div class="page-heading">Welcome to SpeechCare AI</div>
                <div class="page-description">
                    Your intelligent speech recognition workspace.
                    Record, review and improve your transcriptions.
                </div>
                """)

                dashboard_stats = gr.HTML(stats_html([]))

                with gr.Row():

                    with gr.Column(scale=3):

                        gr.HTML("""
                        <div class="panel">
                            <div class="eyebrow">Get started</div>
                            <div class="panel-title">
                                Make communication easier.
                            </div>
                            <p class="muted">
                                Record or upload speech, review the
                                transcription and submit corrections.
                                Your feedback can support future
                                model adaptation.
                            </p>
                        </div>
                        """)

                        dashboard_recent = gr.HTML(
                            recent_activity_html([])
                        )

                    with gr.Column(scale=2):

                        gr.HTML("""
                        <div class="panel">
                            <div class="eyebrow">Quick navigation</div>
                            <div class="panel-title">Your workspace</div>
                            <p class="muted">Speech Studio — Record and transcribe.</p>
                            <p class="muted">Correction Center — Review your text.</p>
                            <p class="muted">Analytics — Explore acoustic metrics.</p>
                            <p class="muted">Adaptive Learning — Track feedback.</p>
                        </div>
                        """)

            # SPEECH STUDIO

            with gr.Column(visible=False) as studio_page:

                gr.HTML("""
                <div class="page-heading">Speech Studio</div>
                <div class="page-description">
                    Record your voice or upload an existing audio file.
                </div>
                """)

                with gr.Row():

                    with gr.Column(scale=3):

                        mic = gr.Audio(
                            sources=["microphone", "upload"],
                            type="numpy",
                            label="Audio input"
                        )

                        with gr.Row():

                            recognise_button = gr.Button(
                                "✦ Recognise Speech",
                                variant="primary"
                            )

                            clear_button = gr.Button(
                                "Clear session",
                                variant="secondary"
                            )

                        raw_output = gr.Textbox(
                            label="Original Whisper transcription",
                            interactive=False,
                            lines=3,
                            placeholder="Original ASR output appears here..."
                        )

                        corrected_output = gr.Textbox(
                            label="NLP-corrected transcription",
                            interactive=False,
                            lines=3,
                            placeholder="Corrected transcription appears here..."
                        )

                    with gr.Column(scale=2):

                        severity_meter = gr.HTML(meter_html(None))

                        gr.HTML("""
                        <div class="panel">
                            <div class="eyebrow">How it works</div>
                            <div class="panel-title">Your speech pipeline</div>
                            <p class="muted">01 · Audio preprocessing</p>
                            <p class="muted">02 · Whisper recognition</p>
                            <p class="muted">03 · NLP text correction</p>
                            <p class="muted">04 · User feedback</p>
                            <p class="muted">05 · Adaptive learning</p>
                        </div>
                        """)

            # CORRECTION CENTER

            with gr.Column(visible=False) as correction_page:

                gr.HTML("""
                <div class="page-heading">Correction Center</div>
                <div class="page-description">
                    Help improve your transcription by correcting
                    what the system misunderstood.
                </div>

                <div class="panel">
                    <div class="eyebrow">Your feedback matters</div>
                    <div class="panel-title">Review your last transcription</div>
                    <p class="muted">
                        First complete recognition in Speech Studio.
                        Then enter the exact words you intended to say.
                    </p>
                </div>
                """)

                correction_input = gr.Textbox(
                    label="What did you actually say?",
                    placeholder="Enter your correct transcription...",
                    lines=5
                )

                save_correction_button = gr.Button(
                    "Save correction",
                    variant="primary"
                )

                gr.HTML("""
                <div class="small-note">
                    Corrections may be used by the configured
                    feedback and adaptation pipeline.
                </div>
                """)

                correction_stats = gr.HTML(learning_html())

            # SPEECH ANALYTICS

            with gr.Column(visible=False) as analytics_page:

                gr.HTML("""
                <div class="page-heading">Speech Analytics</div>
                <div class="page-description">
                    Explore the acoustic research proxy and
                    recognition monitoring metrics.
                </div>
                """)

                analytics_meter = gr.HTML(meter_html(None))
                analytics_stats = gr.HTML(stats_html([]))

                gr.HTML("""
                <div class="panel">
                    <div class="eyebrow">Evaluation methodology</div>
                    <div class="panel-title">Model performance evaluation</div>
                    <p class="muted">
                        WER and CER require ground-truth reference
                        transcripts. They should be calculated on
                        a labelled evaluation dataset, not inferred
                        from the ASR output.
                    </p>
                    <p class="muted">
                        Semantic similarity and intent-F1 should
                        likewise be evaluated against appropriate
                        labelled references.
                    </p>
                    <p class="small-note">
                        The severity index is a research proxy,
                        not a validated clinical score.
                    </p>
                </div>
                """)

            # ADAPTIVE LEARNING

            with gr.Column(visible=False) as learning_page:

                gr.HTML("""
                <div class="page-heading">Adaptive Learning</div>
                <div class="page-description">
                    Monitor saved corrections and model
                    re-adaptation activity.
                </div>
                """)

                learning_stats = gr.HTML(learning_html())

                gr.HTML("""
                <div class="panel">
                    <div class="eyebrow">Learning mechanism</div>
                    <div class="panel-title">Feedback replay system</div>
                    <p class="muted">
                        User corrections are stored and replayed
                        through the configured adaptation workflow
                        after the correction threshold is reached.
                    </p>
                </div>
                """)

                gr.Markdown("### Adaptation records")

                adaptation_records = gr.HTML(
                    adaptation_history_html()
                )

                refresh_learning_button = gr.Button(
                    "Refresh learning status",
                    variant="secondary"
                )

            # SESSION HISTORY

            with gr.Column(visible=False) as history_page:

                gr.HTML("""
                <div class="page-heading">Session History</div>
                <div class="page-description">
                    Review your current session's recognition
                    and correction records.
                </div>
                """)

                history_table_component = gr.Dataframe(
                    headers=HIST_COLS,
                    value=[],
                    interactive=False,
                    wrap=True
                )

                clear_history_button = gr.Button(
                    "Clear session history",
                    variant="secondary"
                )

                gr.HTML("""
                <div class="small-note">
                    Clearing session history does not delete
                    corrections already saved by the backend.
                </div>
                """)

            # ABOUT

            with gr.Column(visible=False) as about_page:

                gr.HTML("""
                <div class="page-heading">About SpeechCare AI</div>
                <div class="page-description">
                    An adaptive NLP-based dysarthric speech
                    recognition research project.
                </div>

                <div class="panel">
                    <div class="eyebrow">Research project</div>
                    <div class="panel-title">
                        Adaptive NLP-Based Dysarthric Speech
                        Recognition for Parkinson's Patients
                    </div>
                    <p class="muted">
                        The project explores speech recognition
                        for dysarthric speech using fine-tuned
                        Whisper, NLP-based correction and
                        feedback-driven model adaptation.
                    </p>
                    <p class="muted">
                        Acoustic feature extraction and speech
                        severity proxies are also explored.
                    </p>
                </div>

                <div class="panel">
                    <div class="eyebrow">Project team</div>
                    <div class="panel-title">Research contributors</div>
                    <p class="muted">Alok Sakunde</p>
                    <p class="muted">Chetali Karan</p>
                    <p class="muted">Nikita Lanke</p>
                    <p class="muted">Project Guide: Dr. Ajitkumar Pundge</p>
                </div>

                <div class="panel">
                    <div class="eyebrow">Research limitations</div>
                    <p class="muted">
                        Offline mode uses a random-initialized
                        miniature Whisper model and synthetic data.
                        It is intended for software demonstrations.
                    </p>
                    <p class="muted">
                        This application is a research prototype,
                        not a medical diagnostic or clinical
                        decision-making tool.
                    </p>
                </div>
                """)

    # ========================================================
    # EVENT CONNECTIONS
    # ========================================================

    page_outputs = [
        dashboard_page,
        studio_page,
        correction_page,
        analytics_page,
        learning_page,
        history_page,
        about_page
    ]

    navigation.change(
        fn=navigate,
        inputs=navigation,
        outputs=page_outputs
    )

    recognition_outputs = [
        raw_output,
        corrected_output,
        severity_meter,
        dashboard_stats,
        recognition_state,
        history_table_component,
        history,
        dashboard_recent,
        learning_stats,
        adaptation_records
    ]

    recognise_button.click(
        fn=recognise,
        inputs=[mic, history],
        outputs=recognition_outputs
    )

    save_outputs = [
        correction_input,
        dashboard_stats,
        history_table_component,
        history,
        dashboard_recent,
        correction_stats,
        learning_stats,
        adaptation_records
    ]

    save_correction_button.click(
        fn=submit_correction,
        inputs=[
            recognition_state,
            correction_input,
            history
        ],
        outputs=save_outputs
    )

    correction_input.submit(
        fn=submit_correction,
        inputs=[
            recognition_state,
            correction_input,
            history
        ],
        outputs=save_outputs
    )

    # Gradio 6.33.1-compatible manual learning refresh.
    refresh_learning_button.click(
        fn=lambda: (
            learning_html(),
            adaptation_history_html()
        ),
        inputs=None,
        outputs=[
            learning_stats,
            adaptation_records
        ]
    )

    # CLEAR SESSION

    clear_outputs = [
        mic,
        raw_output,
        corrected_output,
        correction_input,
        severity_meter,
        dashboard_stats,
        history_table_component,
        recognition_state,
        history,
        dashboard_recent,
        correction_stats,
        learning_stats,
        adaptation_records
    ]

    clear_button.click(
        fn=clear_history,
        inputs=None,
        outputs=clear_outputs
    )

    clear_history_button.click(
        fn=clear_history,
        inputs=None,
        outputs=clear_outputs
    )

    # REFRESH ANALYTICS WHEN HISTORY CHANGES

    def refresh_analytics(history_data):

        latest_severity = None

        if history_data:
            latest_severity = None

        return (
            stats_html(history_data),
            meter_html(latest_severity)
        )

    history.change(
        fn=refresh_analytics,
        inputs=history,
        outputs=[
            analytics_stats,
            analytics_meter
        ]
    )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("             SPEECHCARE AI")
    print("=" * 55)

    print(
        "Mode:",
        "OFFLINE DEMO" if args.offline else "REAL WHISPER"
    )

    if args.offline:
        print(
            "WARNING: Offline model is randomly initialized."
        )

    print("=" * 55)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
