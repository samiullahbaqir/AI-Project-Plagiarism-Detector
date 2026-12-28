import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import joblib
import pandas as pd
import streamlit as st
from pypdf import PdfReader


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def pieces(text, n):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


@st.cache_resource(show_spinner="Loading model...")
def load():
    saved = joblib.load("model.pkl")
    sources = [[pieces(s, n) for n in (1, 3, 5)] for s in saved["sources"]]
    return saved, sources


def check_reference(text, model, sources):
    """Check every sentence against the reference texts."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(words(s)) >= 8] or [text]
    matched = []
    for sentence in sentences:
        mine = [pieces(sentence, n) for n in (1, 3, 5)]
        rows = [[len(src[i] & mine[i]) / max(len(mine[i]), 1) for i in range(3)]
                for src in sources]
        rows = [r for r in rows if r[1] >= 0.15]      # some 3-word match is required
        if rows:
            table = pd.DataFrame(rows, columns=["1-word", "3-word", "5-word"])
            if "Plagiarism" in model.predict(table):
                matched.append(sentence)
    return matched, len(sentences)


def wikipedia(**params):
    url = "https://en.wikipedia.org/w/api.php?" + urlencode({**params, "format": "json"})
    request = Request(url, headers={"User-Agent": "StudentProject/1.0"})
    with urlopen(request, timeout=15) as reply:
        return json.load(reply)["query"]


def check_wikipedia(text):
    w = words(text)
    titles = []
    for start in range(0, min(len(w), 90), 30):
        query = " ".join(w[start:start + 20])
        for page in wikipedia(action="query", list="search", srsearch=query, srlimit=2)["search"]:
            if page["title"] not in titles:
                titles.append(page["title"])
    mine = pieces(text, 5)
    best, best_title = 0, ""
    for title in titles:
        data = wikipedia(action="query", prop="extracts", explaintext=1, titles=title)
        content = next(iter(data["pages"].values())).get("extract", "")
        match = len(mine & pieces(content, 5)) / max(len(mine), 1)
        if match > best:
            best, best_title = match, title
    return best, best_title


st.set_page_config(page_title="Plagiarism Detector", layout="wide")
saved, sources = load()
df = pd.read_csv("plagiarism_big.csv")
scores = saved["results"]
BLUE = "#2F6690"

with st.sidebar:
    st.header("Project Details")
    st.write("**Course:** Artificial Intelligence")
    st.write("**Program:** BS Data Science, 5th Semester")
    st.write(f"**Model:** {saved['best']}")
    st.write(f"**Records:** {len(df):,}")
    st.divider()
    st.caption("Compares text with the project's reference texts and English Wikipedia. "
               "It may miss heavily reworded text or other sources.")

st.title("AI Project: Plagiarism Detector")
st.caption("Text similarity analysis using Natural Language Processing and Machine Learning")
check_tab, dash_tab = st.tabs(["Plagiarism Check", "Model Dashboard"])

with check_tab:
    with st.container(border=True):
        file = st.file_uploader("Upload a document (PDF or TXT)", type=["pdf", "txt"])
        text = st.text_area("Or paste text", height=230,
                            placeholder="Enter at least 20 words")
        clicked = st.button("Check Plagiarism", type="primary", use_container_width=True)

    if clicked:
        if file and file.name.lower().endswith(".pdf"):
            text = " ".join(page.extract_text() or "" for page in PdfReader(file).pages)
        elif file:
            text = file.getvalue().decode("utf-8", "ignore")
        text = " ".join(text.split())

        if len(words(text)) < 20:
            st.warning("Please enter at least 20 words.")
        else:
            with st.spinner("Analysing text..."):
                matched, total = check_reference(text, saved["model"], sources)
                wiki, title, online = 0, "", True
                try:
                    wiki, title = check_wikipedia(text)
                except Exception:
                    online = False

            st.subheader("Result")
            if len(matched) / total >= 0.3 or wiki >= 0.2:
                st.error("**Plagiarism Detected**")
            elif online:
                st.success("**No Plagiarism**")
            else:
                st.warning("No match in reference texts. Wikipedia could not be checked (no internet).")

            a, b, c = st.columns(3)
            a.metric("Words checked", len(words(text)), border=True)
            b.metric("Reference match", f"{len(matched)} of {total} sentences", border=True)
            c.metric("Wikipedia match", f"{wiki:.0%}" if online else "Not checked", border=True)
            if wiki >= 0.2:
                st.write(f"Matching article: **{title}**")
            if matched:
                with st.expander("Matched sentences"):
                    for sentence in matched:
                        st.write("• " + sentence)

with dash_tab:
    best = scores.loc[saved["best"]]
    a, b, c = st.columns(3)
    a.metric("Total records", f"{len(df):,}", border=True)
    b.metric("Accuracy (dataset)", f"{best['Accuracy']:.1%}", border=True)
    c.metric("F1 score (dataset)", f"{best['F1']:.1%}", border=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Class distribution")
        st.bar_chart(df["label"].value_counts(), color=BLUE)
    with right:
        st.subheader("Records by source")
        st.bar_chart(df["origin"].value_counts(), color=BLUE)

    st.subheader("Model comparison")
    st.bar_chart(scores, stack=False, color=[BLUE, "#9DB4C8"])
    st.dataframe(scores.style.format("{:.2%}"), use_container_width=True)
