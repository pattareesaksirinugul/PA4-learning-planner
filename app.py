"""
Learning Path Planner - PA4 (Programming for NLP)
Streamlit + Google Gemini API.

Flow
  Home -> "I know what to learn"      -> [1 API call]  plan
       -> "I don't know yet"          -> [API call 1] 5 suggested skills -> user picks one
                                      -> [API call 2] plan
  Waiting page (ASCII-art tree GIF) -> Output page (pandas DataFrame + PDF download)
"""
import glob
import io
import json
import os
import re
import time
from datetime import date
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ------------------------------------------------------------------ config --
AUTHOR = "ภัสธารีย์ ศักดิ์ศิรินุกูล"            # <-- put your name here
APP_TITLE = "Learning Path Planner"
GIF_PATH = "tree.gif"
CREDIT_URL = "https://github.com/itsdragonfruitmc/Christmas-tree/commits?author=itsdragonfruitmc"
DEFAULT_MODEL = "gemini-3.7-flash"   # can be overridden with GEMINI_MODEL in secrets
FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-2.5-flash"]
MAX_DAYS = 30
TIMEOUT_SECONDS = 180               # stop waiting for Gemini after 3 minutes

COLUMNS = ["Day", "Plan", "Plan description", "Time (min)",
           "Resource", "Link", "Resource description", "Progress"]

# (key, question, example answer shown as placeholder)
QUESTIONS = [
    ("admire_work", "Whose work do you admire?",
     "e.g. Hayao Miyazaki, because of his hand-drawn worlds"),
    ("lifestyle", "Whose lifestyle do you aspire towards?",
     "e.g. a travelling photographer who works from anywhere"),
    ("job", "What do you do for work?",
     "e.g. I'm a university student in linguistics / I work in a bank"),
    ("environment", "What in your environment would you love to help make better?",
     "e.g. less plastic waste in my city, or better English for kids in my village"),
    ("childhood", "What did you love doing as a kid?",
     "e.g. drawing comics, taking apart radios, telling stories to my friends"),
    ("accomplishment", "What one big accomplishment from the last 100 years would you love to have gotten credit for?",
     "e.g. the first photo of a black hole / inventing the internet / eradicating smallpox"),
]

KNOW_EXAMPLES = [
    "I want to learn basic Python for data analysis, starting from zero.",
    "I want to learn how to play acoustic guitar so I can play 5 songs.",
    "I want to understand personal finance and investing as a complete beginner.",
    "I want to learn conversational Japanese for a trip next year.",
]

# ------------------------------------------------------------ Gemini calls --
def _get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def _model_candidates():
    try:
        configured = st.secrets.get("GEMINI_MODEL")
    except Exception:
        configured = None
    models = [configured or DEFAULT_MODEL] + FALLBACK_MODELS
    return list(dict.fromkeys(models))


class GeminiError(Exception):
    """An error with a kind (used by the app) and a friendly message (shown to the user)."""

    def __init__(self, kind: str, message: str, detail: str = ""):
        super().__init__(message)
        self.kind, self.message, self.detail = kind, message, detail


# Kinds where trying again right now would not help
FATAL_KINDS = {"timeout", "busy", "model", "quota", "bad_key", "no_key", "network"}


def _timeout_error() -> GeminiError:
    return GeminiError(
        "timeout",
        f"⏳ Gemini is too busy right now. The answer took longer than {TIMEOUT_SECONDS // 60} minutes, "
        "so we stopped waiting. Please try again in a few minutes.")


def _classify(exc: Exception) -> GeminiError:
    """Turn any exception into a GeminiError with a reason the user can understand."""
    if isinstance(exc, GeminiError):
        return exc
    detail = f"{type(exc).__name__}: {exc}"
    key = _get_api_key()
    if key:
        detail = detail.replace(key, "[hidden]")
    low = detail.lower()
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()

    if "timeout" in type(exc).__name__.lower() or "timed out" in low:
        err = _timeout_error()
        err.detail = detail
        return err
    if "api key" in low or code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return GeminiError("bad_key", "🔑 Error: the Gemini API key is missing, wrong or not allowed. "
                           "Check GEMINI_API_KEY in the app's Secrets.", detail)
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        return GeminiError("quota", "🚦 Error: too many requests or the free quota is used up. "
                           "Please wait a minute (or until tomorrow if the daily quota is gone) and try again.", detail)
    if code == 404 or status == "NOT_FOUND":
        return GeminiError("model", "🤖 Error: the Gemini model name was not found. "
                           "Set GEMINI_MODEL in Secrets to a model your key can use.", detail)
    if code in (500, 502, 503, 504) or status in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"):
        return GeminiError("busy", "⏳ Gemini is overloaded or having problems on Google's side right now. "
                           "Please try again in a few minutes.", detail)
    if code == 400 or status == "INVALID_ARGUMENT":
        return GeminiError("bad_request", "⚠️ Error: Gemini could not accept this request. "
                           "Try shorter or simpler input.", detail)
    if any(w in low for w in ("connect", "network", "name resolution", "unreachable", "ssl")):
        return GeminiError("network", "📡 Error: could not connect to Gemini. "
                           "Check the internet connection and try again.", detail)
    return GeminiError("other", "⚠️ Something unexpected went wrong while talking to Gemini.", detail)


def _generate(prompt: str, grounded: bool, deadline: float) -> str:
    """One Gemini request. grounded=True lets Gemini use Google Search (for real links)."""
    from google import genai
    from google.genai import types

    key = _get_api_key()
    if not key:
        raise GeminiError("no_key", "🔑 Error: GEMINI_API_KEY is missing. Add it to the app's Secrets.")

    if grounded:
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())])
    else:
        config = types.GenerateContentConfig(response_mime_type="application/json")

    last_err = None
    for model in _model_candidates():
        remaining = deadline - time.time()
        if remaining <= 1:
            raise _timeout_error()
        try:
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=int(remaining * 1000)))   # milliseconds
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as e:
            err = _classify(e)
            if err.kind in ("model", "busy"):     # try the next model
                last_err = err
                continue
            raise err
        if not resp.text:
            raise GeminiError("empty", "⚠️ Gemini sent back an empty answer (it may have been blocked "
                              "by a safety filter). Try rewording your input.")
        return resp.text
    raise last_err or GeminiError("other", "⚠️ No Gemini model could be used.")


def _extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start:end + 1])


def _ask_json(prompt: str, validate, try_grounded: bool, deadline: float) -> dict:
    last_err = None
    for grounded in ([True, False] if try_grounded else [False]):
        try:
            data = _extract_json(_generate(prompt, grounded, deadline))
            validate(data)
            return data
        except GeminiError as e:
            if e.kind in FATAL_KINDS:
                raise
            last_err = e
        except (ValueError, KeyError, TypeError, AssertionError) as e:   # bad / incomplete JSON
            last_err = GeminiError("format", "⚠️ Error: Gemini answered in a format the app could not read. "
                                   "Please press the button again.", f"{type(e).__name__}: {e}")
    raise last_err


# ------------------------------------------------------------------ prompts --
def suggest_prompt(answers: dict, language: str) -> str:
    lines = []
    for key, question, _ in QUESTIONS:
        if answers.get(key, "").strip():
            lines.append(f"- {question} {answers[key].strip()}")
    return f"""You are a thoughtful career and learning coach.
A person does not know what to learn yet. Read their answers and look for the
themes behind them (interests, values, strengths, environment, ambitions).

Their answers:
{chr(10).join(lines)}

Suggest EXACTLY 5 different skills or areas of knowledge that fit this person.
Rules:
- Each must be learnable with FREE online resources.
- Each must be specific enough to start learning (e.g. "Data storytelling with Python", not "Computers").
- Make the 5 suggestions meaningfully different from each other.
- For each, explain in 1-2 sentences why it fits THIS person, referring to their answers.
- Write the "skill" and "why" values in {language}.

Respond with ONLY raw JSON (no markdown, no commentary) in this exact shape:
{{"suggestions": [{{"skill": "...", "why": "..."}}]}}"""


def plan_prompt(skill: str, minutes: int, context: str, language: str) -> str:
    extra = f"\nBackground about the learner (use it to personalise the plan):\n{context}\n" if context else ""
    return f"""You are an expert teacher and curriculum designer.
Create a day-by-day learning plan for a complete beginner who wants to learn:
"{skill}"
{extra}
The learner can study at most {minutes} minutes per day.

Rules:
- You decide how many days are needed (minimum 3, maximum {MAX_DAYS}). If the topic is bigger than {MAX_DAYS} days, plan a solid foundation that fits in {MAX_DAYS} days.
- Each day's total estimated time ("minutes") MUST be {minutes} or less. Use most of the time, but never exceed it.
- Days build on each other, from basics to something practical the learner can do or make.
- Give exactly ONE FREE resource per day (article, video, interactive course, official docs, free book...).
- Use only resources you are confident exist. Use the real, working URL. Prefer well-known free sources
  (official documentation, Khan Academy, freeCodeCamp, MIT OpenCourseWare, YouTube channels, Wikipedia, etc.).
  Never invent a URL; if you are unsure of the exact page, link the site's main or course page instead.
- "plan" is a short title for the day. "plan_description" explains the steps to do that day.
- "resource_description" says what the resource is and which part to use.
- "progress" is ONE short milestone note: what the learner should be able to do by the end of the day.
- Write all text values (not the URLs) in {language}.

Respond with ONLY raw JSON (no markdown, no commentary) in this exact shape:
{{"skill": "...", "days": [{{"plan": "...", "plan_description": "...", "minutes": 45,
"resource": "resource name", "link": "https://...", "resource_description": "...", "progress": "..."}}]}}"""


# ---------------------------------------------------------------- pipelines --
def get_suggestions(answers: dict, language: str, deadline: float) -> list:
    def validate(d):
        s = d["suggestions"]
        assert isinstance(s, list) and len(s) >= 1
        assert all("skill" in x for x in s)

    data = _ask_json(suggest_prompt(answers, language), validate, try_grounded=False, deadline=deadline)
    return data["suggestions"][:5]


def build_plan_df(data: dict) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(data["days"], start=1):
        try:
            minutes = int(float(d.get("minutes", 0)))
        except (TypeError, ValueError):
            minutes = 0
        rows.append({
            "Day": i,
            "Plan": str(d.get("plan", "")).strip(),
            "Plan description": str(d.get("plan_description", "")).strip(),
            "Time (min)": minutes,
            "Resource": str(d.get("resource", "")).strip(),
            "Link": str(d.get("link", "")).strip(),
            "Resource description": str(d.get("resource_description", "")).strip(),
            "Progress": str(d.get("progress", "")).strip(),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def get_plan(skill: str, minutes: int, context: str, language: str, deadline: float):
    def validate(d):
        assert isinstance(d["days"], list) and len(d["days"]) >= 1
        assert all("plan" in x for x in d["days"])

    data = _ask_json(plan_prompt(skill, minutes, context, language), validate, try_grounded=True, deadline=deadline)
    df = build_plan_df(data)
    return df, data.get("skill") or skill


# ---------------------------------------------------------------------- PDF --
def _register_font():
    """Use a TTF from ./fonts (needed for Thai etc.); fall back to Helvetica."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    files = sorted(glob.glob(os.path.join("fonts", "*.ttf")))
    regular = [f for f in files if "bold" not in os.path.basename(f).lower()]
    if regular:
        try:
            pdfmetrics.registerFont(TTFont("AppFont", regular[0]))
            return "AppFont", True
        except Exception:
            pass
    return "Helvetica", False


def make_pdf(df: pd.DataFrame, skill: str, author: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font, has_unicode = _register_font()

    def clean(text):
        text = str(text)
        return text if has_unicode else text.encode("cp1252", "replace").decode("cp1252")

    body = ParagraphStyle("body", fontName=font, fontSize=7.5, leading=10)
    head = ParagraphStyle("head", parent=body, textColor=colors.white, fontSize=8)
    title = ParagraphStyle("title", fontName=font, fontSize=16, leading=20)
    sub = ParagraphStyle("sub", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#555555"))

    def p(text, style=body):
        return Paragraph(escape(clean(text)).replace("\n", "<br/>"), style)

    def resource_cell(name, link):
        link = clean(link)
        url = escape(link, {'"': "&quot;"})
        if link.startswith(("http://", "https://")):
            return Paragraph(f'<a href="{url}" color="#1a56db">{escape(clean(name))}</a>'
                             f'<br/><font size="6" color="#666666">{escape(link)}</font>', body)
        return p(name)

    header = ["Day", "Plan", "Plan description", "Min", "Resource", "Resource description", "Progress"]
    data = [[Paragraph(h, head) for h in header]]
    for _, r in df.iterrows():
        data.append([
            p(r["Day"]), p(r["Plan"]), p(r["Plan description"]), p(r["Time (min)"]),
            resource_cell(r["Resource"], r["Link"]),
            p(r["Resource description"]), p(r["Progress"]),
        ])

    widths = [28, 100, 185, 28, 155, 140, 146]      # = 782pt, fits landscape A4
    table = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for i in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f2f5fa")))
    table.setStyle(TableStyle(style))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font if has_unicode else "Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(30, 18, clean(f"{APP_TITLE} by {author}"))
        canvas.drawRightString(812, 18, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=30, rightMargin=30,
                            topMargin=28, bottomMargin=34, title=f"Learning plan: {clean(skill)}")
    doc.build([
        p(f"Learning plan: {skill}", title),
        p(f"{len(df)} days | {int(df['Time (min)'].sum())} minutes in total | "
          f"created {date.today():%d %B %Y}", sub),
        Spacer(1, 8), table,
    ], onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------- UI state --
def init_state():
    defaults = {
        "page": "home", "job": None, "error": None,
        "answers": {}, "suggestions": None, "chosen": None,
        "plan_df": None, "plan_skill": None, "plan_minutes": None,
        "scroll_to_time": False, "scroll_count": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def go(page):
    st.session_state.page = page
    st.rerun()


def reset_all():
    for k in ["job", "error", "answers", "suggestions", "chosen", "plan_df", "plan_skill", "plan_minutes"]:
        st.session_state.pop(k, None)
    for q in QUESTIONS:
        st.session_state.pop(f"q_{q[0]}", None)
    st.session_state.page = "home"
    st.rerun()


def start_job(job: dict):
    st.session_state.job = job
    st.session_state.error = None
    go("waiting")


def show_error():
    err = st.session_state.get("error")
    if not err:
        return
    if isinstance(err, str):
        st.error(err)
        return
    box = st.warning if err["kind"] in ("timeout", "busy") else st.error
    box(err["message"])
    if err.get("detail"):
        with st.expander("Technical details"):
            st.code(err["detail"])


# -------------------------------------------------------------------- pages --
def home_page():
    st.title(f"🎓 {APP_TITLE}")
    st.markdown(
        "Tell the app what you want to learn and how much time you have each day. "
        "It builds a **day-by-day study plan** with **free resources**, a description of each step, "
        "and a milestone to check your progress. Not sure what to learn? It can help you find out."
    )
    st.subheader("How it works")
    st.markdown(
        "1. Choose whether you already know what you want to learn.\n"
        "2. Answer a few questions and tell us how many minutes you can study per day.\n"
        "3. Wait a moment while the AI plans your days.\n"
        "4. Get your plan as a table and download it as a PDF."
    )
    with st.expander("Tips for typing good input"):
        st.markdown(
            "- Be specific: say **what** you want to learn and **why or for what goal**.\n"
            "- Mention your level (complete beginner, some experience...).\n"
            "- Be realistic about your daily time. The plan never goes over it.\n"
            "- Short sentences work best, like the examples on the next page."
        )
    st.subheader("Do you already know what you want to learn?")
    c1, c2 = st.columns(2)
    if c1.button("✅ Yes, I know what I want to learn", use_container_width=True):
        go("know")
    if c2.button("🤔 No, help me find out", use_container_width=True):
        go("dontknow")


def time_input(key):
    return st.number_input(
        "How many minutes can you study per day?", min_value=10, max_value=480,
        value=60, step=10, key=key)


def know_page():
    st.title("What do you want to learn?")
    show_error()
    st.markdown("**Examples of what you could type:**")
    for ex in KNOW_EXAMPLES:
        st.markdown(f"- *{ex}*")
    with st.form("know_form"):
        skill = st.text_area("What do you want to learn?", height=100,
                             placeholder="e.g. I want to learn basic Python for data analysis, starting from zero.")
        minutes = time_input("know_minutes")
        submitted = st.form_submit_button("Create my plan", type="primary")
    if submitted:
        if len(skill.strip()) < 3:
            st.warning("Please tell us what you want to learn.")
        else:
            start_job({"kind": "plan", "skill": skill.strip(), "minutes": int(minutes),
                       "context": "", "back": "know", "next": "output"})
    if st.button("← Back"):
        go("home")


def dontknow_page():
    st.title("Let's find what you should learn")
    show_error()
    suggestions = st.session_state.suggestions

    if not suggestions:
        st.markdown("Answer as many questions as you like. Short, honest answers are enough "
                    "(at least one is needed).")
        with st.form("dontknow_form"):
            answers = {}
            for key, question, example in QUESTIONS:
                answers[key] = st.text_input(question, placeholder=example, key=f"q_{key}")
            submitted = st.form_submit_button("Suggest skills for me", type="primary")
        if submitted:
            if not any(v.strip() for v in answers.values()):
                st.warning("Please answer at least one question.")
            else:
                st.session_state.answers = answers
                start_job({"kind": "suggest", "back": "dontknow", "next": "dontknow"})
        if st.button("← Back"):
            go("home")
        return

    st.subheader("Here are 5 skills that might suit you. Click one:")
    for i, s in enumerate(suggestions):
        with st.container(border=True):
            st.markdown(f"**{s['skill']}**")
            st.write(s.get("why", ""))
            if st.button("Choose this", key=f"choose_{i}"):
                st.session_state.chosen = s["skill"]
                st.session_state.scroll_to_time = True
                st.session_state.scroll_count += 1      # new number every click, so it scrolls every time
                st.rerun()

    chosen = st.session_state.chosen
    if chosen:
        st.markdown('<div id="time-section"></div>', unsafe_allow_html=True)
        st.success(f"You chose: **{chosen}**")
        if st.session_state.get("scroll_to_time"):
            components.html(
                f"""
                <script>
                // click number {st.session_state.scroll_count}
                setTimeout(function () {{
                    var el = window.parent.document.getElementById("time-section");
                    if (el) {{ el.scrollIntoView({{behavior: "smooth", block: "start"}}); }}
                }}, 300);
                </script>
                """,
                height=0,
            )
            st.session_state.scroll_to_time = False
        with st.form("time_form"):
            minutes = time_input("dont_minutes")
            submitted = st.form_submit_button("Create my plan", type="primary")
        if submitted:
            ctx = "\n".join(f"- {q}: {st.session_state.answers[k]}"
                            for k, q, _ in QUESTIONS if st.session_state.answers.get(k, "").strip())
            start_job({"kind": "plan", "skill": chosen, "minutes": int(minutes),
                       "context": ctx, "back": "dontknow", "next": "output"})

    c1, c2 = st.columns(2)
    if c1.button("↺ Change my answers"):
        st.session_state.suggestions = None
        st.session_state.chosen = None
        st.rerun()
    if c2.button("← Home"):
        go("home")


def waiting_page():
    job = st.session_state.job
    if not job:
        go("home")
        return
    st.markdown('<div id="waiting-section"></div>', unsafe_allow_html=True)
    components.html(
        """
        <script>
        function goToWaiting() {
            var el = window.parent.document.getElementById("waiting-section");
            if (el) { el.scrollIntoView({behavior: "smooth", block: "start"}); }
        }
        setTimeout(goToWaiting, 150);
        setTimeout(goToWaiting, 700);   // once more after the image has loaded
        </script>
        """,
        height=0,
    )
    st.title("✨ Working on it...")
    if os.path.exists(GIF_PATH):
        st.image(GIF_PATH, caption="Building your learning plan...", width=400)
        st.caption(f"ASCII art Christmas tree by [itsdragonfruitmc]({CREDIT_URL})")
    else:
        st.info("Building your learning plan...")

    language = st.session_state.get("language", "English")
    deadline = time.time() + TIMEOUT_SECONDS          # give up after 3 minutes
    try:
        if job["kind"] == "suggest":
            st.session_state.suggestions = get_suggestions(st.session_state.answers, language, deadline)
            st.session_state.chosen = None
        else:
            df, skill = get_plan(job["skill"], job["minutes"], job["context"], language, deadline)
            st.session_state.plan_df = df
            st.session_state.plan_skill = skill
            st.session_state.plan_minutes = job["minutes"]
        target = job["next"]
    except Exception as e:
        err = _classify(e)
        st.session_state.error = {"kind": err.kind, "message": err.message, "detail": err.detail}
        target = job["back"]
    go(target)


def output_page():
    df = st.session_state.plan_df
    if df is None:
        go("home")
        return
    skill = st.session_state.plan_skill
    limit = st.session_state.plan_minutes

    st.title(f"📅 Your plan: {skill}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Days", len(df))
    c2.metric("Total study time", f"{int(df['Time (min)'].sum())} min")
    c3.metric("Daily limit", f"{limit} min")

    if (df["Time (min)"] > limit).any():
        st.warning("Some days are planned longer than your daily limit. "
                   "You can regenerate the plan or adjust those days yourself.")

    st.dataframe(
        df, hide_index=True,
        column_config={
            "Day": st.column_config.NumberColumn(width="small"),
            "Plan": st.column_config.TextColumn(width="medium"),
            "Plan description": st.column_config.TextColumn(width="large"),
            "Time (min)": st.column_config.NumberColumn(width="small"),
            "Resource": st.column_config.TextColumn(width="medium"),
            "Link": st.column_config.LinkColumn(width="medium"),
            "Resource description": st.column_config.TextColumn(width="large"),
            "Progress": st.column_config.TextColumn(width="medium"),
        },
    )
    st.caption("Tip: AI can make mistakes. Please check that each link works before you rely on it.")

    d1, d2 = st.columns(2)
    try:
        pdf_bytes = make_pdf(df, skill, AUTHOR)
        d1.download_button("⬇️ Download as PDF", pdf_bytes, file_name="learning_plan.pdf",
                           mime="application/pdf", type="primary", use_container_width=True)
        if st.session_state.get("language") != "English" and not glob.glob("fonts/*.ttf"):
            st.info("This PDF may show '?' for non-English text. "
                    "Add a Unicode .ttf font (for example Noto Sans Thai) to the fonts/ folder.")
    except Exception as e:
        d1.error(f"Could not create the PDF: {e}")
    d2.download_button("⬇️ Download as CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="learning_plan.csv", mime="text/csv", use_container_width=True)

    if st.button("🔄 Start over"):
        reset_all()


# --------------------------------------------------------------------- main --
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="wide")
    init_state()

    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption(f"Created by **{AUTHOR}**")
        lang = st.selectbox("Plan language", ["English", "Thai"], key="language")
        st.caption("Programming for NLP - PA4")

    page = st.session_state.page
    {"home": home_page, "know": know_page, "dontknow": dontknow_page,
     "waiting": waiting_page, "output": output_page}.get(page, home_page)()

    if page != "waiting":
        st.divider()
        st.caption(f"Made by {AUTHOR} · Powered by Google Gemini · "
                   f"ASCII tree by [itsdragonfruitmc]({CREDIT_URL})")


if __name__ == "__main__":
    main()
