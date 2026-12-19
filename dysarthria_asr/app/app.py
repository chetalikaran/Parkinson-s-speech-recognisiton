"""
SpeechCare AI — multi-caregiver research prototype.

Caregiver authentication is handled by Gradio's server-side auth hook.
Patient records and sessions are stored in SQLite and scoped to the
authenticated caregiver. Audio is processed in memory and not retained.
"""
from __future__ import annotations

import argparse
import getpass
import html
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import librosa

from dsr import asr as A
from dsr import data as D
from dsr.config import ASRConfig, FeedbackConfig, SAMPLE_RATE
from dsr.correction import LexiconCorrector
from dsr.pipeline import DSRPipeline
from dsr import caregiver_db as DB


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--adapter")
    parser.add_argument("--lexicon")
    parser.add_argument("--min_corrections", type=int, default=20)
    parser.add_argument("--register-caregiver", action="store_true",
                        help="Create a caregiver account in the terminal and exit.")
    return parser.parse_known_args()[0]


args = parse_args()
DB.init_db()

if args.register_caregiver:
    print("Create a SpeechCare AI caregiver account")
    email = input("Email: ").strip().lower()
    password = getpass.getpass("Password (minimum 10 characters): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        raise SystemExit("Passwords do not match.")
    try:
        DB.create_caregiver(email, password)
        print(f"Caregiver account created for {email}. Start the app and sign in.")
    except ValueError as exc:
        raise SystemExit(str(exc))
    raise SystemExit(0)


# One shared inference model. Caregiver corrections are intentionally NOT
# fed into a shared online adaptation store; that would mix patient data.
cfg = ASRConfig(base_model=args.model, strategy="lora")
if args.offline:
    model, proc = A.tiny_offline_whisper()
else:
    model, proc = A.load_whisper(args.model)

if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
else:
    model = A.apply_strategy(model, cfg)

if args.lexicon:
    corrector = LexiconCorrector.load(args.lexicon)
elif args.offline:
    corrector = LexiconCorrector().fit_text(D.SYN_SENTENCES)
else:
    corrector = LexiconCorrector()

# Store path is separate from caregiver data. This pipeline is used for
# inference only; user corrections are persisted in caregiver_db.
pipe = DSRPipeline(
    model, proc, corrector, cfg,
    FeedbackConfig(store_path=str(ROOT / "data" / "inference_only_unused.jsonl"),
                   min_new_corrections=args.min_corrections),
    use_generate=not args.offline
)


APP_NAME = "SpeechCare AI"
NAV_ITEMS = ["Dashboard", "Patients", "Speech Studio", "Correction Center",
             "Speech Analytics", "Adaptive Learning", "Session History", "About"]
TABLE_HEADERS = ["Date", "Raw transcription", "NLP output", "Caregiver correction", "Severity proxy", "Status"]


def current_user(request: gr.Request) -> str:
    email = getattr(request, "username", None)
    if not email:
        raise gr.Error("Your session has expired. Please sign in again.")
    return email


def authenticate(username: str, password: str) -> bool:
    # First-time credentials create an account; existing emails must verify
    # their stored password. A duplicate email with a wrong password fails.
    if DB.authenticate(username, password):
        return True
    try:
        DB.create_caregiver(username, password)
        return True
    except ValueError:
        return False


def patient_choices(email):
    return [(f'{p["display_name"]}  ·  #{p["id"]}', str(p["id"]))
            for p in DB.list_patients(email)]


def patient_table_html(email):
    patients = DB.list_patients(email)
    if not patients:
        return '<div class="empty">No patients added yet. Add your first patient above.</div>'
    rows = ""
    for p in patients:
        age = "—" if p["age"] is None else str(p["age"])
        rows += (
            "<tr><td>" + html.escape(p["display_name"]) +
            "</td><td>" + age +
            "</td><td>" + html.escape(p["created_at"]) +
            "</td><td>Active</td></tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Patient</th><th>Age</th>'
        '<th>Added</th><th>Status</th></tr></thead><tbody>' + rows +
        "</tbody></table></div>"
    )


def dashboard_html(email):
    counts = DB.dashboard_counts(email)
    return f"""
    <div class="stats">
      <div class="stat"><span>Patients</span><strong>{counts['patients']}</strong></div>
      <div class="stat"><span>Speech sessions</span><strong>{counts['sessions']}</strong></div>
      <div class="stat"><span>Corrections saved</span><strong>{counts['corrections']}</strong></div>
    </div>
    <div class="panel">
      <div class="eyebrow">Caregiver workspace</div>
      <h3>Patient-centred speech records</h3>
      <p>Choose a patient before starting a speech session. Each caregiver account can access only its own patient profiles and records.</p>
    </div>
    """


def severity_html(value):
    if value is None:
        label, score = "Not available", "—"
    else:
        label = "Research proxy"
        score = f"{float(value):.3f}"
    return f"""
    <div class="panel">
      <div class="eyebrow">Acoustic analysis</div>
      <h3>Experimental speech index</h3>
      <div class="score">{html.escape(score)}</div>
      <p>This is an experimental acoustic proxy, not a validated clinical severity score or diagnosis.</p>
    </div>
    """


def initial_load(request: gr.Request):
    email = current_user(request)
    return gr.update(choices=patient_choices(email), value=None), dashboard_html(email), patient_table_html(email)


def sessions_table(email, patient_id):
    if not patient_id:
        return []
    rows = DB.list_sessions(email, int(patient_id))
    return [[r["created_at"], r["raw_transcript"], r["corrected_transcript"],
             r["caregiver_correction"], "—" if r["severity_proxy"] is None else f'{r["severity_proxy"]:.3f}',
             r["status"]] for r in rows]


def refresh_patients(request: gr.Request):
    email = current_user(request)
    return gr.update(choices=patient_choices(email)), patient_table_html(email), dashboard_html(email)


def add_patient(name, age, notes, request: gr.Request):
    email = current_user(request)
    try:
        age_value = None if age in (None, "") else int(age)
        DB.create_patient(email, name, age_value, notes or "")
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc))
    choices = patient_choices(email)
    return (
        gr.update(choices=choices, value=choices[-1][1] if choices else None),
        patient_table_html(email),
        dashboard_html(email),
        "",
        None,
        "",
        ""
    )


def archive_selected(patient_id, request: gr.Request):
    email = current_user(request)
    if not patient_id:
        raise gr.Error("Select a patient to archive.")
    try:
        DB.archive_patient(email, int(patient_id))
    except (ValueError, PermissionError) as exc:
        raise gr.Error(str(exc))
    return (
        gr.update(choices=patient_choices(email), value=None),
        patient_table_html(email),
        dashboard_html(email),
        []
    )


def correction_history_html(email, patient_id):
    if not patient_id:
        return '<div class="empty">Select a patient to view saved corrections.</div>'
    rows = DB.list_sessions(email, int(patient_id))
    rows = [r for r in rows if r["caregiver_correction"]]
    if not rows:
        return '<div class="empty">No caregiver corrections have been saved for this patient.</div>'
    body = ""
    for row in rows:
        body += (
            '<div class="panel"><div class="eyebrow">' +
            html.escape(row["created_at"]) + '</div><p><b>ASR:</b> ' +
            html.escape(row["raw_transcript"]) + '</p><p><b>Confirmed:</b> ' +
            html.escape(row["caregiver_correction"]) + '</p></div>'
        )
    return body


def patient_analytics_html(email, patient_id):
    if not patient_id:
        return '<div class="empty">Select a patient to view analytics.</div>'
    rows = DB.list_sessions(email, int(patient_id))
    n = len(rows)
    corrected = sum(bool(r["caregiver_correction"]) for r in rows)
    scores = [float(r["severity_proxy"]) for r in rows if r["severity_proxy"] is not None]
    avg = "N/A" if not scores else f"{sum(scores) / len(scores):.3f}"
    return f"""
    <div class="stats">
      <div class="stat"><span>Sessions</span><strong>{n}</strong></div>
      <div class="stat"><span>Confirmed corrections</span><strong>{corrected}</strong></div>
      <div class="stat"><span>Mean acoustic proxy</span><strong>{avg}</strong></div>
    </div>
    <div class="panel"><p>These values describe stored research sessions only. The acoustic proxy is not a clinical severity measurement and should not be interpreted as disease progression.</p></div>
    """


def patient_learning_html(email, patient_id):
    if not patient_id:
        return '<div class="empty">Select a patient to view feedback status.</div>'
    rows = DB.list_sessions(email, int(patient_id))
    corrected = sum(bool(r["caregiver_correction"]) for r in rows)
    return f"""
    <div class="stats">
      <div class="stat"><span>Patient sessions</span><strong>{len(rows)}</strong></div>
      <div class="stat"><span>Caregiver-confirmed corrections</span><strong>{corrected}</strong></div>
    </div>
    <div class="panel"><h3>Patient-isolated feedback</h3>
    <p>Caregiver corrections are stored under this patient and caregiver account. Automatic online fine-tuning is intentionally disabled in the multi-caregiver app so one patient's corrections cannot silently update a model used by other caregivers. A reviewed, consented training export can be prepared separately.</p></div>
    """


def patient_changed(patient_id, request: gr.Request):
    email = current_user(request)
    if not patient_id:
        empty = '<div class="empty">Select a patient to view their records.</div>'
        return [], empty, empty, empty, empty
    patient = DB.get_patient(email, int(patient_id))
    if not patient:
        raise gr.Error("That patient is not available in your account.")
    info = (
        f'<div class="panel"><div class="eyebrow">Selected patient</div>'
        f'<h3>{html.escape(patient["display_name"])}</h3>'
        f'<p>{html.escape(patient["notes"] or "No caregiver notes added.")}</p></div>'
    )
    return (
        sessions_table(email, int(patient_id)),
        info,
        correction_history_html(email, int(patient_id)),
        patient_analytics_html(email, int(patient_id)),
        patient_learning_html(email, int(patient_id))
    )


def to_mono16k(audio):
    if audio is None:
        return None
    sr, y = audio
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("The audio recording is empty.")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if np.max(np.abs(y)) > 1:
        y = y / 32768.0
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return y.astype(np.float32)


def recognise(audio, patient_id, request: gr.Request):
    email = current_user(request)
    if not patient_id:
        raise gr.Error("Add or select a patient before recognising speech.")
    patient = DB.get_patient(email, int(patient_id))
    if not patient or patient["archived"]:
        raise gr.Error("Select an active patient from your own account.")
    if audio is None:
        raise gr.Error("Record speech or upload an audio file first.")
    try:
        y = to_mono16k(audio)
        result = pipe.recognise(y)
        session_id = DB.add_session(
            email, int(patient_id), result["raw"], result["corrected"],
            result.get("severity_index")
        )
        state = {
            "session_id": session_id,
            "patient_id": int(patient_id),
            "raw": result["raw"],
            "corrected": result["corrected"],
            "severity": result.get("severity_index")
        }
        return (
            result["raw"], result["corrected"], severity_html(result.get("severity_index")),
            state, sessions_table(email, int(patient_id)), dashboard_html(email),
            correction_history_html(email, int(patient_id)),
            patient_analytics_html(email, int(patient_id)),
            patient_learning_html(email, int(patient_id))
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Speech recognition failed: {exc}")


def save_correction(state, correction, patient_id, request: gr.Request):
    email = current_user(request)
    if not state or not patient_id:
        raise gr.Error("Recognise a recording for the selected patient first.")
    if int(state["patient_id"]) != int(patient_id):
        raise gr.Error("The selected patient changed. Recognise the audio again.")
    if not (correction or "").strip():
        raise gr.Error("Enter the caregiver-confirmed transcription.")
    try:
        DB.save_correction(email, state["session_id"], int(patient_id), correction)
        return (
            "Correction saved to this patient's private record.",
            sessions_table(email, int(patient_id)),
            dashboard_html(email),
            correction_history_html(email, int(patient_id)),
            patient_analytics_html(email, int(patient_id)),
            patient_learning_html(email, int(patient_id)),
            ""
        )
    except PermissionError as exc:
        raise gr.Error(str(exc))


CSS = """
:root { --bg:#101114; --surface:#191a1f; --surface2:#202127; --border:#30323a; --gold:#e7b84b; --text:#f2f0eb; --muted:#999ba6; }
body,.gradio-container { background:var(--bg)!important; color:var(--text)!important; }
.gradio-container { max-width:1500px!important; font-family:Inter,system-ui,sans-serif!important; }
footer { display:none!important; }
#header { border-bottom:1px solid var(--border); padding:12px 0 18px; margin-bottom:18px; }
.brand { color:var(--gold); font-size:26px; font-weight:800; letter-spacing:-1px; }
.sub { color:var(--muted); font-size:11px; letter-spacing:2px; text-transform:uppercase; }
#sidebar { background:#17181d; border:1px solid var(--border); border-radius:16px; padding:14px; }
.panel,.stat { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:18px; margin:10px 0; }
.eyebrow { color:var(--gold); font-size:11px; text-transform:uppercase; letter-spacing:1.5px; font-weight:700; }
h1,h2,h3 { color:var(--text)!important; }
p { color:var(--muted); line-height:1.65; }
.stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:12px 0; }
.stat span { color:var(--muted); display:block; font-size:12px; }
.stat strong { display:block; color:#f6d77c; font-size:30px; margin-top:8px; }
.score { font-size:34px; font-weight:800; color:#f6d77c; margin:10px 0; }
.empty { padding:25px; text-align:center; border:1px dashed var(--border); border-radius:12px; color:var(--muted); }
.table-wrap { overflow-x:auto; border:1px solid var(--border); border-radius:12px; }
table { width:100%; border-collapse:collapse; }
th,td { text-align:left; padding:12px; border-bottom:1px solid var(--border); }
th { color:var(--gold); font-size:12px; }
td { color:var(--text); }
button.primary { background:var(--gold)!important; color:#191919!important; font-weight:800!important; border:0!important; }
@media(max-width:850px){.stats{grid-template-columns:1fr 1fr;}}
"""


theme = gr.themes.Default(primary_hue="amber", secondary_hue="slate", neutral_hue="slate")

with gr.Blocks(title=APP_NAME, theme=theme, css=CSS) as demo:
    selected_patient = gr.State(None)
    last_result = gr.State(None)

    gr.HTML('<div id="header"><div class="brand">✦ SpeechCare AI</div><div class="sub">Adaptive speech research workspace</div></div>')

    with gr.Row():
        with gr.Column(scale=1, min_width=220, elem_id="sidebar"):
            gr.Markdown("### Caregiver workspace")
            navigation = gr.Radio(NAV_ITEMS, value="Dashboard", label="Navigation")
            gr.Markdown("**Active patient**")
            patient_dropdown = gr.Dropdown(choices=[], label="Patient profile", interactive=True,
                                           allow_custom_value=False, info="Select a patient for speech sessions.")
            refresh_button = gr.Button("Refresh patient list", size="sm")
            gr.Markdown("Sign out using the account menu at the top of the page.")
        with gr.Column(scale=5):
            with gr.Column(visible=True) as dashboard_page:
                gr.Markdown("# Dashboard\nYour private caregiver workspace.")
                dashboard_stats = gr.HTML()
                gr.HTML('<div class="panel"><div class="eyebrow">Workflow</div><h3>Manage patient speech records</h3><p>1. Add a patient profile. 2. Select that patient. 3. Record or upload speech. 4. Review the transcription and save a caregiver-confirmed correction.</p></div>')

            with gr.Column(visible=False) as patients_page:
                gr.Markdown("# Patient management\nCreate and manage patient profiles in your account.")
                with gr.Row():
                    with gr.Column():
                        patient_name = gr.Textbox(label="Patient display name", placeholder="Enter patient name")
                        patient_age = gr.Number(label="Age (optional)", precision=0, minimum=1, maximum=120)
                        patient_notes = gr.Textbox(label="Caregiver notes (optional)", lines=3)
                        add_patient_button = gr.Button("Add patient", variant="primary")
                        patient_status = gr.Textbox(label="Status", interactive=False)
                    with gr.Column():
                        patients_html = gr.HTML()
                        archive_button = gr.Button("Archive selected patient", variant="secondary")

            with gr.Column(visible=False) as studio_page:
                gr.Markdown("# Speech Studio\nSelect a patient in the sidebar before starting.")
                audio_input = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Record or upload speech")
                recognise_button = gr.Button("Recognise speech", variant="primary")
                with gr.Row():
                    raw_output = gr.Textbox(label="Whisper transcription", lines=4, interactive=False)
                    corrected_output = gr.Textbox(label="NLP-corrected output", lines=4, interactive=False)
                severity_output = gr.HTML()
                correction_input = gr.Textbox(label="Caregiver-confirmed transcription", lines=3,
                                               placeholder="Enter the words the patient intended to say.")
                save_button = gr.Button("Save correction", variant="primary")
                correction_status = gr.Textbox(label="Feedback status", interactive=False)

            with gr.Column(visible=False) as correction_page:
                gr.Markdown("# Correction Center\nReview caregiver-confirmed corrections for the selected patient.")
                correction_records = gr.HTML('<div class="empty">Select a patient to view saved corrections.</div>')

            with gr.Column(visible=False) as analytics_page:
                gr.Markdown("# Speech Analytics\nPatient-specific research summaries.")
                analytics_records = gr.HTML('<div class="empty">Select a patient to view analytics.</div>')

            with gr.Column(visible=False) as learning_page:
                gr.Markdown("# Adaptive Learning\nTrack feedback without mixing records across caregivers.")
                learning_records = gr.HTML('<div class="empty">Select a patient to view feedback status.</div>')

            with gr.Column(visible=False) as history_page:
                gr.Markdown("# Session history\nRecords are filtered to the selected patient.")
                selected_patient_info = gr.HTML('<div class="empty">Select a patient to view their history.</div>')
                history_table = gr.Dataframe(headers=TABLE_HEADERS, value=[], interactive=False, wrap=True)

            with gr.Column(visible=False) as about_page:
                gr.Markdown(
                    """# About SpeechCare AI
**Adaptive NLP-Based Dysarthric Speech Recognition for Parkinson's Patients**

The research prototype explores Whisper-based speech recognition, NLP correction, acoustic analysis and caregiver-confirmed feedback.

**Project team:** Alok Sakunde, Chetali Karan and Nikita Lanke  
**Guide:** Dr. Ajitkumar Pundge

The MDVR-KCL add-on experiment is a separate Parkinson's-vs-healthy voice classification task. Neither output is a clinical diagnosis. This prototype is not validated for medical decision-making.

**Privacy design:** caregiver accounts are authenticated server-side; patient/session database queries are scoped to the signed-in caregiver; audio is processed in memory and is not stored by this app. Protect the SQLite database and host machine, and do not deploy real patient data publicly without a privacy/security review."""
                )

    page_map = [dashboard_page, patients_page, studio_page, correction_page,
                analytics_page, learning_page, history_page, about_page]
    navigation.change(
        fn=lambda p: [gr.update(visible=(p == name)) for name in NAV_ITEMS],
        inputs=navigation, outputs=page_map
    )

    refresh_button.click(refresh_patients, outputs=[patient_dropdown, patients_html, dashboard_stats])
    add_patient_button.click(
        add_patient,
        inputs=[patient_name, patient_age, patient_notes],
        outputs=[patient_dropdown, patients_html, dashboard_stats, patient_status, patient_age, patient_notes, patient_name]
    )
    archive_button.click(
        archive_selected, inputs=patient_dropdown,
        outputs=[patient_dropdown, patients_html, dashboard_stats, history_table]
    )
    patient_dropdown.change(
        patient_changed, inputs=patient_dropdown,
        outputs=[history_table, selected_patient_info, correction_records,
                 analytics_records, learning_records]
    )
    recognise_button.click(
        recognise, inputs=[audio_input, patient_dropdown],
        outputs=[raw_output, corrected_output, severity_output, last_result, history_table,
                 dashboard_stats, correction_records, analytics_records, learning_records]
    )
    save_button.click(
        save_correction, inputs=[last_result, correction_input, patient_dropdown],
        outputs=[correction_status, history_table, dashboard_stats, correction_records,
                 analytics_records, learning_records, correction_input]
    )

    demo.load(
        initial_load,
        inputs=None,
        outputs=[patient_dropdown, dashboard_stats, patients_html]
    )


if __name__ == "__main__":
    print("=" * 56)
    print("SPEECHCARE AI — CAREGIVER PORTAL")
    print("Mode:", "OFFLINE DEMO" if args.offline else "WHISPER")
    print("Caregiver accounts are created with:")
    print("  python app/app.py --register-caregiver")
    print("=" * 56)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        auth=authenticate,
        auth_message="Existing caregiver: sign in with your email and password. First time here? Enter a valid email and a new password (10+ characters) to create your account. No email verification is configured in this research prototype."
    )
