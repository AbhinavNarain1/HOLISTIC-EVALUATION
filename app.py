# app.py
import os
import sys
import math
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime

# Optional AI libs (may be heavy). We'll fallback gracefully if unavailable.
try:
    import openai
    OPENAI_PACKAGE_AVAILABLE = True
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    if OPENAI_API_KEY:
        openai.api_key = OPENAI_API_KEY
        OPENAI_AVAILABLE = True
    else:
        OPENAI_AVAILABLE = False
except Exception:
    OPENAI_PACKAGE_AVAILABLE = False
    OPENAI_AVAILABLE = False

# Transformers for NLP (teacher remark sentiment / embedding). Optional.
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
    # instantiate sentiment pipeline lazily (cache)
except Exception:
    TRANSFORMERS_AVAILABLE = False

# sklearn for ML risk model
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    import joblib
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

# ---------------- Page config ----------------
st.set_page_config(page_title="School ERP — AI+NLP+LLM", layout="wide")

# ---------------- Filenames ----------------
STUDENT_FILE = "student_hdi_final.xlsx"
EXAM_FILE = "exam_marks_class8A.xlsx"
TEACHER_FILE = "teachers.xlsx"
ML_MODEL_FILE = "risk_model.joblib"

# ---------------- Session defaults ----------------
defaults = {
    "logged_in": False,
    "username": "",
    "teacher_name": "",
    "role": "",
    "class_assigned": "",
    "section_assigned": "",
    "subject_assigned": ""
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------- Ensure files exist ----------------
def ensure_files_exist():
    if not os.path.exists(TEACHER_FILE):
        df = pd.DataFrame([
            {"username":"admin","password":"admin123","teacher_name":"System Admin","role":"Admin","class":8,"section":"A","subject":"All"},
            {"username":"t8a","password":"pass123","teacher_name":"Rahul Sharma","role":"Teacher","class":8,"section":"A","subject":"Mathematics"}
        ])
        df.to_excel(TEACHER_FILE, index=False)

    if not os.path.exists(STUDENT_FILE):
        df = pd.DataFrame([
            {"student_id":1,"name":"Aman Kumar","class":8,"section":"A","avg_marks_norm":72,"attendance_score_norm":88,
             "confidence_score_norm":65,"behavior_score_norm":80,"communication_score_norm":70,"sports_score_norm":60,
             "participation_score_norm":75,"parental_score_norm":70,"HDI":74,"teacher_remark":"Good written work; hesitant in class."},
            {"student_id":2,"name":"Neha Verma","class":8,"section":"A","avg_marks_norm":55,"attendance_score_norm":68,
             "confidence_score_norm":50,"behavior_score_norm":60,"communication_score_norm":58,"sports_score_norm":48,
             "participation_score_norm":52,"parental_score_norm":45,"HDI":55,"teacher_remark":"Misses classes occasionally; needs encouragement."},
        ])
        df.to_excel(STUDENT_FILE, index=False)

    if not os.path.exists(EXAM_FILE):
        df = pd.DataFrame([{"student_id":1,"class":8,"section":"A","exam_name":"UT1","subject":"Mathematics","marks":72,"max_marks":100,"date":pd.Timestamp("2025-09-01")}])
        df.to_excel(EXAM_FILE, index=False)

ensure_files_exist()

# ---------------- Load / Save helpers ----------------
def load_students():
    return pd.read_excel(STUDENT_FILE)

def load_exams():
    return pd.read_excel(EXAM_FILE)

def load_teachers():
    return pd.read_excel(TEACHER_FILE)

def save_students(df):
    df.to_excel(STUDENT_FILE, index=False)

def save_exams(df):
    df.to_excel(EXAM_FILE, index=False)

def save_teachers(df):
    df.to_excel(TEACHER_FILE, index=False)

# ---------------- NLP: teacher remark analysis ----------------
@st.cache_resource
def get_sentiment_pipeline():
    if not TRANSFORMERS_AVAILABLE:
        return None
    try:
        # distilbert SST-2 is small and effective for sentiment
        pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        return pipe
    except Exception:
        return None

def analyze_teacher_remark(remark):
    """
    Return: dict {sentiment_label, sentiment_score (0-100)}
    If transformers not available, return neutral.
    """
    pipe = get_sentiment_pipeline()
    if pipe and isinstance(remark, str) and remark.strip():
        try:
            out = pipe(remark[:512])[0]
            label = out.get("label","NEUTRAL")
            score = out.get("score",0.5)
            # map to 0-100: positive -> higher, negative -> lower
            if label.lower().startswith("pos"):
                return {"sentiment":"positive","sentiment_score": int(score*100)}
            elif label.lower().startswith("neg"):
                return {"sentiment":"negative","sentiment_score": int((1-score)*100)}
            else:
                return {"sentiment":"neutral","sentiment_score": int(score*100)}
        except Exception:
            return {"sentiment":"neutral","sentiment_score":50}
    else:
        return {"sentiment":"neutral","sentiment_score":50}

# ---------------- Combine numeric + NLP into derived features ----------------
def combine_confidence(student):
    """
    Combine numeric confidence score and teacher-remark derived confidence influence.
    Returns a combined confidence percentage.
    """
    numeric = float(student.get("confidence_score_norm", 50))
    remark = str(student.get("teacher_remark","") or "")
    nlp = analyze_teacher_remark(remark)
    # heuristic: if remark negative -> reduce confidence, if positive -> boost
    adj = (nlp["sentiment_score"] - 50) / 100.0  # -0.5..+0.5
    combined = numeric * 0.7 + (50 + adj*50) * 0.3  # weighted
    return max(0, min(100, combined))

# ---------------- Risk model: Train / predict ----------------
@st.cache_data(show_spinner=False)
def train_risk_model(students_df):
    """
    Train a RandomForest classifier to predict risk (HDI < 55 => risk).
    Returns model, report (str), feature_importances dict.
    """
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn / joblib not available")

    df = students_df.copy().fillna(0)
    # feature engineering: use core numeric features + derived NLP confidence
    df["derived_confidence"] = df.apply(lambda r: combine_confidence(r), axis=1)

    feature_cols = [
        "avg_marks_norm","attendance_score_norm","derived_confidence",
        "behavior_score_norm","communication_score_norm","sports_score_norm",
        "participation_score_norm","parental_score_norm"
    ]
    # Ensure columns exist
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0

    X = df[feature_cols].values
    y = (df["HDI"] < 55).astype(int).values  # 1 => at risk

    if len(df) < 5:
        # small data → use rule-based pseudo-train (create a simple model with default)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        report = classification_report(y_test, preds, zero_division=0)
        acc = accuracy_score(y_test, preds)
        # Save model
        joblib.dump(model, ML_MODEL_FILE)
        # compute feature importances
        importances = dict(zip(feature_cols, model.feature_importances_.round(3)))
        return model, f"Accuracy: {acc:.3f}\n\n{report}", importances

    # fallback small dataset
    joblib.dump(model, ML_MODEL_FILE)
    importances = dict(zip(feature_cols, model.feature_importances_.round(3)))
    return model, "Trained on small dataset (fallback).", importances

def load_risk_model_if_exists():
    if SKLEARN_AVAILABLE and os.path.exists(ML_MODEL_FILE):
        try:
            return joblib.load(ML_MODEL_FILE)
        except Exception:
            return None
    return None

def predict_risk(student, model=None):
    """
    Returns tuple (risk_label, risk_score(0-100), reason_list)
    If model not available, use composite heuristic.
    """
    reason = []
    # derive features
    conf = combine_confidence(student)
    marks = float(student.get("avg_marks_norm",50))
    att = float(student.get("attendance_score_norm",50))
    beh = float(student.get("behavior_score_norm",50))

    if model is None:
        model = load_risk_model_if_exists()

    if model is not None and SKLEARN_AVAILABLE:
        feat_vals = np.array([[marks, att, conf,
                               float(student.get("behavior_score_norm",50)),
                               float(student.get("communication_score_norm",50)),
                               float(student.get("sports_score_norm",50)),
                               float(student.get("participation_score_norm",50)),
                               float(student.get("parental_score_norm",50))]])
        prob = model.predict_proba(feat_vals)[0][1] if hasattr(model, "predict_proba") else float(model.predict(feat_vals)[0])
        risk_score = float(prob) * 100
    else:
        # composite heuristic
        risk_score = ( (100-marks)*0.4 + (100-att)*0.3 + (100-conf)*0.3 )
        risk_score = max(0, min(100, risk_score))

    if risk_score > 65:
        label = "High"
    elif risk_score > 40:
        label = "Medium"
    else:
        label = "Low"

    # build explainability reasons
    if marks < 50: reason.append("Low marks")
    if att < 70: reason.append("Low attendance")
    if conf < 60: reason.append("Low confidence")
    if beh < 60: reason.append("Behavior concerns")
    # include sentiment from teacher remark
    remark_analysis = analyze_teacher_remark(student.get("teacher_remark",""))
    if remark_analysis["sentiment"] == "negative":
        reason.append("Negative teacher remark sentiment")

    return label, int(risk_score), reason

def analyze_student_profile(student):
    """
    Converts raw numeric scores into structured, explainable labels.
    This is the MAIN AI analysis layer (before LLM).
    """

    def level(score):
        if score >= 75:
            return "High"
        elif score >= 55:
            return "Moderate"
        else:
            return "Low"

    analysis = {
        "academics": level(student.get("avg_marks_norm", 0)),
        "attendance": level(student.get("attendance_score_norm", 0)),
        "confidence": level(student.get("confidence_score_norm", 0)),
        "behavior": level(student.get("behavior_score_norm", 0)),
        "communication": level(student.get("communication_score_norm", 0)),
        "sports": level(student.get("sports_score_norm", 0)),
        "participation": level(student.get("participation_score_norm", 0)),
        "parental_support": level(student.get("parental_score_norm", 0)),
    }

    # HDI interpretation (NEP-aligned)
    hdi = student.get("HDI", 0)
    if hdi >= 80:
        analysis["hdi_level"] = "Excellent holistic development"
    elif hdi >= 60:
        analysis["hdi_level"] = "Satisfactory holistic development"
    else:
        analysis["hdi_level"] = "Needs structured intervention"

    return analysis

# ---------------- Rule-based feedback (existing, readable) ----------------
def rule_based_feedback(student):
    suggestions = []
    # (same script as earlier, concise)
    if student["avg_marks_norm"] >= 75:
        suggestions.append("📘 Academics: Strong understanding. Give project/app problems for depth.")
    elif student["avg_marks_norm"] >= 55:
        suggestions.append("📘 Academics: Satisfactory — regular short quizzes and revision recommended.")
    else:
        suggestions.append("📘 Academics: Needs remedial sessions and structured practice.")

    if student["attendance_score_norm"] < 70:
        suggestions.append("🕒 Attendance: Irregular; coordinate with parents and plan catch-up sessions.")
    else:
        suggestions.append("🕒 Attendance: Satisfactory; supports continuity.")

    if student["confidence_score_norm"] < 60:
        suggestions.append("💪 Confidence: Use short presentations and peer-support to build self-expression.")
    else:
        suggestions.append("💪 Confidence: Healthy; encourage leadership roles.")

    if student["communication_score_norm"] < 60:
        suggestions.append("🗣 Communication: Use role-play and guided speaking tasks.")
    else:
        suggestions.append("🗣 Communication: Good — encourage debates and group tasks.")

    if student["behavior_score_norm"] < 60:
        suggestions.append("🧠 Behavior: Mentoring & positive reinforcement recommended.")
    else:
        suggestions.append("🧠 Behavior: Positive classroom behavior observed.")

    if student["participation_score_norm"] < 60:
        suggestions.append("🙋 Participation: Low — assign structured roles and tasks.")
    else:
        suggestions.append("🙋 Participation: Active participant; build on this.")

    if student["sports_score_norm"] >= 70:
        suggestions.append("🏅 Sports: Strength — use teams to build leadership.")
    else:
        suggestions.append("🏅 Sports: Encourage more physical activity.")

    if student["parental_score_norm"] < 60:
        suggestions.append("👨‍👩‍👧 Parental: Limited — schedule regular parent-teacher actions.")
    else:
        suggestions.append("👨‍👩‍👧 Parental: Supportive involvement.")

    if student["HDI"] >= 80:
        suggestions.append("🌟 Overall: Excellent progress — provide advanced opportunities.")
    elif student["HDI"] >= 55:
        suggestions.append("📈 Overall: Balanced development — targeted support can improve outcomes.")
    else:
        suggestions.append("⚠️ Overall: Structured support needed.")

    return "\n\n".join(suggestions)

# ---------------- LLM prompt & call (OpenAI) ----------------
def build_llm_prompt_for_student(student, analysis, risk_label, risk_score, reasons):
    """
    Build a structured prompt for the LLM to generate teacher + parent feedback.
    Use the structured analysis, risk assessment, and feature importance (if available).
    """
    bullets = "\n".join([f"- {k}: {v}" for k,v in analysis.items()])
    reasons_txt = "; ".join(reasons) if reasons else "None"
    prompt = f"""
You are a senior school counselor and experienced educator.

Given the structured analysis below, generate:
1) Four concise teacher suggestions (classroom actions)
2) Two concise parent suggestions (home support)

Rules:
- Base your language ONLY on the provided labels and numbers.
- Do not invent or hallucinate new numeric facts.
- Be specific, actionable and short (max 20 words per bullet).
- Label the sections exactly as "Teacher Suggestions:" and "Parent Suggestions:" with bullets.

Student:
Name: {student.get('name')}
Class: {student.get('class')} Section: {student.get('section')}
HDI: {student.get('HDI')}
Risk: {risk_label} (score {risk_score})
Risk Reasons: {reasons_txt}

Structured Analysis:
{bullets}

Now, output exactly:

Teacher Suggestions:
- ...
- ...
- ...
- ...

Parent Suggestions:
- ...
- ...

(Do not output any extra text.)
"""
    return prompt

@st.cache_data(show_spinner=False)
def call_openai_chat(prompt, model="gpt-4o-mini", temperature=0.3):
    if not OPENAI_AVAILABLE or not OPENAI_PACKAGE_AVAILABLE:
        raise RuntimeError("OpenAI not configured or package missing.")
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"user","content":prompt}],
            temperature=temperature,
            max_tokens=400
        )
        # support different response shapes
        try:
            return resp.choices[0].message.content.strip()
        except Exception:
            return resp.choices[0].text.strip()
    except Exception as e:
        raise RuntimeError(str(e))

def generate_llm_feedback(student, analysis, risk_label, risk_score, reasons):
    prompt = build_llm_prompt_for_student(student, analysis, risk_label, risk_score, reasons)
    return call_openai_chat(prompt)

# ---------------- Hybrid feedback entrypoint ----------------
def get_feedback(student, use_llm=False):
    """
    Returns final feedback text.
    If use_llm True and OpenAI available → use LLM with structured inputs.
    Otherwise return scripted feedback.
    """
    # prepare structured analysis
    analysis = analyze_student_profile(student)
    # ensure numerical derived fields exist
    label, risk_score, reasons = predict_risk(student)
    risk_label = label

    if use_llm and OPENAI_AVAILABLE:
        try:
            text = generate_llm_feedback(student, analysis, risk_label, risk_score, reasons)
            if isinstance(text, str) and len(text.strip()) > 30:
                return text
            else:
                st.warning("LLM returned weak text — falling back to scripted feedback.")
        except Exception as e:
            st.warning("LLM error — falling back to scripted feedback: " + str(e))

    # fallback to rule-based full text
    # We'll append an explainability short section
    base = rule_based_feedback(student)
    expl = f"\n\n⚙️ Explainability: Risk={risk_label}({risk_score}), Reasons: {', '.join(reasons) if reasons else 'None'}"
    return base + expl

# ---------------- PDF generation ----------------
def generate_pdf_report(student, feedback_text):
    fname = f"Report_{student['name'].replace(' ','_')}_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
    c = canvas.Canvas(fname, pagesize=A4)
    w, h = A4
    y = h - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Holistic Student Report Card")
    y -= 28
    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"Name: {student['name']}")
    y -= 16
    c.drawString(50, y, f"Class: {student['class']}  Section: {student['section']}")
    y -= 16
    c.drawString(50, y, f"HDI: {student['HDI']}")
    y -= 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Feedback:")
    y -= 14
    c.setFont("Helvetica", 10)
    for line in feedback_text.splitlines():
        if not line.strip():
            y -= 8
            continue
        # basic wrapping
        while len(line) > 100:
            c.drawString(60, y, line[:100])
            line = line[100:]
            y -= 12
            if y < 50:
                c.showPage()
                y = h - 50
        c.drawString(60, y, line)
        y -= 12
        if y < 50:
            c.showPage()
            y = h - 50
    c.save()
    return fname

# ---------------- Login / logout ----------------
def login():
    st.title("🔐 Login")
    u = st.text_input("Username", key="login_user")
    p = st.text_input("Password", type="password", key="login_pass")
    if st.button("Login", key="login_btn"):
        teachers = load_teachers()
        row = teachers[(teachers.username == u) & (teachers.password == p)]
        if row.empty:
            st.error("Invalid credentials")
        else:
            r = row.iloc[0]
            st.session_state.logged_in = True
            st.session_state.username = r["username"]
            st.session_state.teacher_name = r["teacher_name"]
            st.session_state.role = r["role"]
            st.session_state.class_assigned = r["class"]
            st.session_state.section_assigned = r["section"]
            st.session_state.subject_assigned = r["subject"]
            st.rerun()

def logout():
    st.session_state.clear()
    st.rerun()

# ---------------- START ----------------
if not st.session_state.logged_in:
    login()
    st.stop()

students = load_students()
exams = load_exams()
teachers = load_teachers()

# ---------------- Sidebar & settings ----------------
st.sidebar.title("👤 User Panel")
st.sidebar.write(f"**Name:** {st.session_state.teacher_name}")
st.sidebar.write(f"**Role:** {st.session_state.role}")
st.sidebar.write(f"Subject: {st.session_state.subject_assigned}")
st.sidebar.button("Logout", on_click=logout, key="logout_btn")

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ AI Settings")
use_llm = st.sidebar.checkbox("Enhance feedback using LLM (OpenAI)", value=False, key="llm_toggle")
use_nlp = st.sidebar.checkbox("Enable teacher-remark NLP analysis", value=True, key="nlp_toggle")

if use_llm and not OPENAI_AVAILABLE:
    st.sidebar.error("OpenAI key not configured — LLM disabled.")
    use_llm = False

# ---------------- Menu ----------------
menu_options = ["Dashboard", "Update Scores", "Add Exam Marks"]
if st.session_state.role == "Admin":
    menu_options += ["Add Student", "Assign Teacher", "AI Tools"]
page = st.sidebar.radio("Menu", menu_options, index=0, key="menu_radio")

# ---------------- Access control ----------------
if st.session_state.role == "Admin":
    selected_class = st.sidebar.selectbox("Class", sorted(students["class"].unique()), key="sel_class")
    selected_section = st.sidebar.selectbox("Section", sorted(students[students["class"] == selected_class]["section"].unique()), key="sel_section")
else:
    selected_class = st.session_state.class_assigned
    selected_section = st.session_state.section_assigned

filtered_students = students[
    (students["class"] == selected_class) & (students["section"] == selected_section)
]

# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.title(f"Class {selected_class} - Section {selected_section} — Dashboard")
    if filtered_students.empty:
        st.warning("No students in this class/section.")
    else:
        sel = st.selectbox("Select Student", filtered_students["student_id"].astype(str) + " - " + filtered_students["name"], key="dashboard_student_select")
        sid = int(sel.split(" - ")[0])
        student = filtered_students[filtered_students["student_id"] == sid].iloc[0]

        # derive some values
        # update combined confidence if NLP enabled
        if use_nlp:
            derived_conf = combine_confidence(student)
        else:
            derived_conf = student.get("confidence_score_norm", 50)

        # Feature df
        feat_df = pd.DataFrame({
            "Area": ["Marks","Attendance","Confidence","Behavior","Communication","Sports","Participation","Parental"],
            "Score": [
                student["avg_marks_norm"],
                student["attendance_score_norm"],
                round(derived_conf,1),
                student["behavior_score_norm"],
                student["communication_score_norm"],
                student["sports_score_norm"],
                student["participation_score_norm"],
                student["parental_score_norm"]
            ]
        })

        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=student["HDI"],
            title={"text": "Holistic Development Index (HDI)"},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"darkblue"},
                   "steps":[{"range":[0,40],"color":"#ffcccc"},{"range":[40,70],"color":"#fff2cc"},{"range":[70,100],"color":"#ccffcc"}]}
        ))
        st.plotly_chart(fig_gauge, use_container_width=True, key="hdi_gauge")

        # Professional bar
        fig_bar = px.bar(feat_df, x="Area", y="Score", text="Score", range_y=[0,100], title="Feature-wise Performance", color="Score", color_continuous_scale="Blues")
        fig_bar.update_layout(title_x=0.5, yaxis_title="Score (%)")
        st.plotly_chart(fig_bar, use_container_width=True, key="pro_bar")

        # Radar
        fig_radar = px.line_polar(feat_df, r="Score", theta="Area", line_close=True, range_r=[0,100], title="Holistic Development Radar")
        fig_radar.update_traces(fill="toself")
        st.plotly_chart(fig_radar, use_container_width=True, key="pro_radar")

        # Pie
        fig_pie = px.pie(feat_df, names="Area", values="Score", hole=0.45, title="Overall Performance Distribution")
        st.plotly_chart(fig_pie, use_container_width=True, key="pro_pie")

        # Strength vs improvement
        feat_df["Category"] = feat_df["Score"].apply(lambda x: "Strength" if x >= 70 else "Needs Improvement")
        fig_strength = px.bar(feat_df, x="Area", y="Score", color="Category", title="Strength vs Improvement", color_discrete_map={"Strength":"green","Needs Improvement":"red"})
        st.plotly_chart(fig_strength, use_container_width=True, key="pro_strength")

        # Risk
        model = load_risk_model_if_exists()
        risk_label, risk_score, reasons = predict_risk(student, model)
        st.markdown(f"**Risk Level:** `{risk_label}`  —  **Score:** {risk_score} / 100")
        if reasons:
            st.info("Key reasons: " + ", ".join(reasons))

        # Teacher remark sentiment (if enabled)
        remark = student.get("teacher_remark","")
        if use_nlp:
            r_ana = analyze_teacher_remark(remark)
            st.write("**Teacher remark sentiment:**", r_ana["sentiment"], f"({r_ana['sentiment_score']}%)")
        st.write("**Teacher remark:**", remark or "—")

        # Feedback (hybrid)
        st.subheader("🤖 Feedback")
        feedback_text = get_feedback(student, use_llm=use_llm)
        st.markdown(feedback_text)

        # PDF
        if st.button("📄 Generate PDF Report", key="pdf_btn"):
            pdf = generate_pdf_report(student, feedback_text)
            with open(pdf, "rb") as f:
                st.download_button("Download PDF", f, file_name=pdf, key="pdf_download_btn")

# ---------------- UPDATE SCORES ----------------
if page == "Update Scores":
    st.title("✏️ Update Student Scores")
    if filtered_students.empty:
        st.warning("No students to update.")
    else:
        sel = st.selectbox("Select Student", filtered_students["student_id"].astype(str) + " - " + filtered_students["name"], key="update_student")
        sid = int(sel.split(" - ")[0])
        idx = students.index[students["student_id"] == sid][0]

        with st.form("update_scores_form"):
            avg = st.number_input("Marks", 0.0, 100.0, students.at[idx, "avg_marks_norm"])
            att = st.number_input("Attendance", 0.0, 100.0, students.at[idx, "attendance_score_norm"])
            conf = st.number_input("Confidence", 0.0, 100.0, students.at[idx, "confidence_score_norm"])
            beh = st.number_input("Behavior", 0.0, 100.0, students.at[idx, "behavior_score_norm"])
            comm = st.number_input("Communication", 0.0, 100.0, students.at[idx, "communication_score_norm"])
            sport = st.number_input("Sports", 0.0, 100.0, students.at[idx, "sports_score_norm"])
            part = st.number_input("Participation", 0.0, 100.0, students.at[idx, "participation_score_norm"])
            parent = st.number_input("Parental Involvement", 0.0, 100.0, students.at[idx, "parental_score_norm"])
            remark = st.text_area("Teacher Remark (short)", value=students.at[idx, "teacher_remark"] if "teacher_remark" in students.columns else "", key="remark_input")
            submit = st.form_submit_button("Save Scores & Remark")

        if submit:
            students.loc[idx, [
                "avg_marks_norm", "attendance_score_norm", "confidence_score_norm",
                "behavior_score_norm", "communication_score_norm", "sports_score_norm",
                "participation_score_norm", "parental_score_norm"
            ]] = [avg, att, conf, beh, comm, sport, part, parent]
            students.at[idx, "teacher_remark"] = remark
            save_students(students)
            st.success("✅ Scores and remark updated successfully")

# ---------------- ADD EXAM MARKS ----------------
if page == "Add Exam Marks":
    st.title("📝 Add Exam Marks")
    if filtered_students.empty:
        st.warning("No students to add exam marks.")
    else:
        sel = st.selectbox("Student", filtered_students["student_id"].astype(str) + " - " + filtered_students["name"], key="exam_student")
        sid = int(sel.split(" - ")[0])
        exam = st.selectbox("Exam", ["UT1", "Quarterly", "Half-Yearly", "Annual"], key="exam_type")
        subject = st.text_input("Subject", st.session_state.subject_assigned, key="exam_subject")
        marks = st.number_input("Marks", 0.0, key="exam_marks")
        max_marks = st.number_input("Max Marks", 1.0, key="exam_max")
        date = st.date_input("Exam Date", key="exam_date")
        if st.button("Save Exam", key="save_exam_btn"):
            exams.loc[len(exams)] = [sid, selected_class, selected_section, exam, subject, marks, max_marks, date]
            save_exams(exams)
            st.success("✅ Exam marks added")

# ---------------- ADD STUDENT + DELETE ----------------
if page == "Add Student" and st.session_state.role == "Admin":
    st.title("➕ Add Student")
    name = st.text_input("Student Name", key="add_student_name")
    if st.button("Add Student", key="add_student_btn"):
        if students["student_id"].dtype.kind in 'iuf':
            new_id = int(students["student_id"].max()) + 1
        else:
            new_id = len(students) + 1
        new_row = [new_id, name, selected_class, selected_section, 50,75,50,50,50,50,50,50,50, ""]
        # maintain columns order if teacher_remark exists
        cols = list(students.columns)
        students.loc[len(students)] = dict(zip(cols, new_row[:len(cols)]))
        save_students(students)
        st.success("✅ Student added successfully")

    st.divider()
    st.subheader("🗑️ Delete Student")
    if filtered_students.empty:
        st.info("No students to delete.")
    else:
        del_sel = st.selectbox("Select Student to Delete", filtered_students["student_id"].astype(str) + " - " + filtered_students["name"], key="delete_student")
        del_id = int(del_sel.split(" - ")[0])
        if st.button("❌ Delete Student", key="delete_student_btn"):
            students = students[students["student_id"] != del_id]
            save_students(students)
            st.warning("Student deleted")

# ---------------- ASSIGN TEACHER ----------------
if page == "Assign Teacher" and st.session_state.role == "Admin":
    st.title("👨‍🏫 Assign Teacher")
    teacher = st.selectbox("Teacher", teachers[teachers.role == "Teacher"]["teacher_name"], key="assign_teacher_select")
    cls = st.selectbox("Class", [6,7,8,9,10,11,12], key="assign_class")
    sec = st.selectbox("Section", ["A","B","C"], key="assign_section")
    sub = st.text_input("Subject", key="assign_subject")
    if st.button("Assign", key="assign_btn"):
        teachers.loc[teachers.teacher_name == teacher, ["class", "section", "subject"]] = [cls, sec, sub]
        save_teachers(teachers)
        st.success("✅ Teacher assigned successfully")

# ---------------- AI Tools (Admin) ----------------
if page == "AI Tools" and st.session_state.role == "Admin":
    st.title("🧠 AI Tools & Model Management")
    st.write("Use these tools to train risk model, inspect feature importance, and manage AI settings.")
    st.write(f"Transformers available: {TRANSFORMERS_AVAILABLE}; OpenAI available: {OPENAI_AVAILABLE}; scikit-learn: {SKLEARN_AVAILABLE}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Train Risk Model (RandomForest)", key="train_model_btn"):
            try:
                model, report, importances = train_risk_model(students)
                st.success("Model trained and saved to " + ML_MODEL_FILE)
                st.text_area("Train report", value=str(report), height=200)
                st.write("Feature importances:", importances)
            except Exception as e:
                st.error("Training failed: " + str(e))

        if st.button("Load existing model & show importances", key="load_model_btn"):
            m = load_risk_model_if_exists()
            if m is None:
                st.warning("No model file found.")
            else:
                st.success("Model loaded.")
                # show feature importances if available
                try:
                    imps = dict(zip(["avg_marks_norm","attendance_score_norm","derived_confidence","behavior_score_norm","communication_score_norm","sports_score_norm","participation_score_norm","parental_score_norm"], m.feature_importances_.round(3)))
                    st.write("Feature importances:", imps)
                except Exception:
                    st.info("Model loaded, but feature importances not available.")

    with col2:
        st.write("Run risk predictions on selected student (Dashboard also shows this).")
        if st.button("Run risk for all students (preview)", key="run_all_risk_btn"):
            m = load_risk_model_if_exists()
            rows = []
            for _, r in students.iterrows():
                lab, score, reasons = predict_risk(r, m)
                rows.append({"student_id":r["student_id"], "name":r["name"], "risk":lab, "score":score})
            st.dataframe(pd.DataFrame(rows))

    st.markdown("---")
    st.write("NLP tools")
    if TRANSFORMERS_AVAILABLE:
        st.success("Transformers installed. Teacher-remark sentiment available.")
        if st.button("Sample remark sentiment", key="sample_sent_btn"):
            sample = students.iloc[0].get("teacher_remark","")
            st.write("Sample remark:", sample)
            st.write(analyze_teacher_remark(sample))
    else:
        st.warning("Transformers not installed — install `transformers` and `torch` to enable remark NLP.")

    st.markdown("---")
    st.write("LLM (OpenAI) tools")
    if OPENAI_AVAILABLE:
        st.success("OpenAI configured. LLM can be used from Dashboard when 'Enhance feedback using LLM' is checked.")
        if st.button("LLM test (small)", key="llm_test_btn"):
            # run a small test on first student
            try:
                s = students.iloc[0]
                analysis = analyze_student_profile(s)
                lab, score, reasons = predict_risk(s, load_risk_model_if_exists())
                out = generate_llm_feedback(s, analysis, lab, score, reasons)
                st.text_area("LLM output", value=out, height=300)
            except Exception as e:
                st.error("LLM test failed: " + str(e))
    else:
        st.warning("OpenAI not configured. Set OPENAI_API_KEY env var to enable LLM.")

# ---------------- END ----------------
