import re
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


# ==========================================================
# PAGE CONFIGURATION AND STYLE
# ==========================================================

st.set_page_config(
    page_title="Student Feedback Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "student_feedback_model"

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f7ff 0%, #eef4ff 55%, #f8f5ff 100%);
    color: #18233b;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172554 0%, #263b75 100%);
}
[data-testid="stSidebar"] * { color: #fff !important; }
.main .block-container { padding-top: 1.8rem; max-width: 1450px; }
.hero {
    background: linear-gradient(110deg, #243b80, #4169c8 58%, #7657c8);
    padding: 28px 32px; border-radius: 22px; color: white;
    margin-bottom: 20px; box-shadow: 0 10px 28px rgba(38,59,117,.18);
}
.hero h1 { color: white !important; margin: 0 0 8px; }
.hero p { color: #e8edff !important; font-size: 1.05rem; margin: 0; }
div[data-testid="stMetric"] {
    background: white; border: 1px solid #e1e8f5; padding: 17px 19px;
    border-radius: 16px; box-shadow: 0 5px 18px rgba(31,54,100,.06);
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #243b80 !important; font-size: 1.9rem; font-weight: 750;
}
.stButton > button, .stDownloadButton > button {
    min-height: 3rem; border-radius: 12px; font-weight: 700;
    font-size: 1rem; padding: .5rem 1.2rem; border: 0;
    background: linear-gradient(100deg, #3157b7, #7256c7); color: white;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(100deg, #25469c, #6044b4); color: white;
}
.stTextArea textarea, .stTextInput input {
    border-radius: 11px !important; background: white !important;
    color: #18233b !important;
}
.section-title { color: #243b80; font-size: 1.35rem; font-weight: 750; margin: 12px 0; }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL LOADING
# ==========================================================

@st.cache_resource
def load_models():
    filenames = [
        "tfidf_vectorizer.pkl",
        "kmeans_model.pkl",
        "cluster_names.pkl"
    ]
    for folder in (MODEL_DIR, BASE_DIR):
        if all((folder / filename).is_file() for filename in filenames):
            return (
                joblib.load(folder / "tfidf_vectorizer.pkl"),
                joblib.load(folder / "kmeans_model.pkl"),
                joblib.load(folder / "cluster_names.pkl")
            )
    raise FileNotFoundError(
        "Could not find the three model files. Place them in "
        "student_feedback_model beside app.py."
    )


try:
    vectorizer, kmeans, cluster_names = load_models()
except Exception as exc:
    st.error("The trained model files could not be loaded.")
    st.code(str(exc))
    st.stop()


# ==========================================================
# PREPROCESSING: SAME AS COLAB STEP 8
# ==========================================================

generic_phrases = [
    "one concern is that",
    "a recurring problem is that",
    "it would be good to maintain the current standard",
    "in my experience",
    "overall",
    "i appreciate that",
    "students often find that",
    "please collect student input before making further changes",
    "the university should review this issue and provide a clear update",
    "a simple improvement plan and timely follow up would help students"
]


def improved_preprocessing(text):
    text = str(text).lower()
    for phrase in generic_phrases:
        text = text.replace(phrase, " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_cluster(feedback):
    cleaned = improved_preprocessing(feedback)
    if not cleaned:
        return None
    return int(kmeans.predict(vectorizer.transform([cleaned]))[0])


# Unit-length cluster centres, used to measure how close a comment is to its topic.
CENTERS_NORMALISED = kmeans.cluster_centers_ / np.linalg.norm(
    kmeans.cluster_centers_, axis=1, keepdims=True
)

# Below this cosine similarity a comment shares almost no vocabulary with any
# topic (e.g. "The library closes too early"). K-Means still forces it into a
# cluster, so we flag it for a human instead of trusting the label.
LOW_CONFIDENCE_THRESHOLD = 0.10


def centroid_similarity(feedback):
    """Cosine similarity between a comment and its closest cluster centre (0 to 1)."""
    cleaned = improved_preprocessing(feedback)
    if not cleaned:
        return 0.0
    vector = vectorizer.transform([cleaned])
    if vector.nnz == 0:
        return 0.0
    return float((vector @ CENTERS_NORMALISED.T).max())


def topic_name(cluster_id):
    return cluster_names.get(int(cluster_id), f"Cluster {cluster_id}")


def representative_comments(data, cluster_id, number=3):
    """Most typical comments of a cluster: highest similarity to the cluster centre."""
    subset = data[data["Cluster"] == cluster_id]
    if subset.empty:
        return subset
    if "Centroid similarity" in subset.columns:
        subset = subset.sort_values("Centroid similarity", ascending=False)
    # Skip repeated identical comments so each example adds new information.
    return subset.drop_duplicates(subset="Feedback").head(number)


def top_words(cluster_id, number=10):
    names = vectorizer.get_feature_names_out()
    center = kmeans.cluster_centers_[int(cluster_id)]
    indices = center.argsort()[::-1][:number]
    return [names[i] for i in indices]


def mask_personal_information(text):
    """Basic masking only; this does not guarantee complete anonymization."""
    text = str(text)
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                  "[EMAIL]", text)
    text = re.sub(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)",
                  "[PHONE]", text)
    text = re.sub(r"\b(?:roll|student|registration|enrolment)\s*(?:no\.?|number|id)?\s*[:#-]?\s*[A-Za-z0-9/-]{4,}\b",
                  "[STUDENT_ID]", text, flags=re.IGNORECASE)
    # Self-identification and titled names, e.g. "my name is Riya", "Prof. Sharma".
    text = re.sub(r"\b(my name is|i am|this is)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?",
                  r"\1 [NAME]", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Madam)\.?\s+[A-Z][a-z]+",
                  r"\1 [NAME]", text)
    return text


def build_summary(data):
    rows = []
    for cid in range(kmeans.n_clusters):
        subset = data[data["Cluster"] == cid]
        if subset.empty:
            sample = "No comments available"
        else:
            # Use the most typical comment (closest to the cluster centre), not just the first row.
            best = representative_comments(data, cid, 1)
            sample = mask_personal_information(str(best.iloc[0]["Feedback"]))
        rows.append({
            "Theme Name": topic_name(cid),
            "Top Words": ", ".join(top_words(cid, 8)),
            "Number of Comments": int(len(subset)),
            "Sample Comment": sample
        })
    return pd.DataFrame(rows)


def has_multiple_concerns(text):
    parts = re.split(r"(?<=[.!?;])\s+|\bbut\b|\bhowever\b|\bwhereas\b", str(text), flags=re.IGNORECASE)
    meaningful = [p.strip() for p in parts if len(p.strip().split()) >= 3]
    return len(meaningful) >= 2


def split_and_predict_topics(text):
    parts = re.split(r"(?<=[.!?;])\s+|\bbut\b|\bhowever\b|\bwhereas\b", str(text), flags=re.IGNORECASE)
    results = []
    for part in parts:
        part = part.strip(" ,")
        if len(part.split()) >= 3:
            cid = predict_cluster(part)
            if cid is not None:
                results.append({"Sentence / concern": part, "Suggested topic": topic_name(cid)})
    return results


def prepare_feedback_data(frame):
    if "feedback_text" not in frame.columns:
        raise ValueError("CSV must contain a column named 'feedback_text'.")
    result = frame.copy()
    result["Feedback"] = result["feedback_text"].fillna("").astype(str).str.strip()
    result = result[result["Feedback"] != ""].copy()
    result["Cluster"] = result["Feedback"].apply(predict_cluster)
    result = result[result["Cluster"].notna()].copy()
    result["Cluster"] = result["Cluster"].astype(int)
    result["Suggested Topic"] = result["Cluster"].apply(topic_name)
    result["Centroid similarity"] = result["Feedback"].apply(centroid_similarity).round(3)
    result["Low-confidence flag"] = result["Centroid similarity"] < LOW_CONFIDENCE_THRESHOLD
    result["Human Approved Topic"] = ""
    result["Human Approved Topics (multiple allowed)"] = ""
    result["Relevant?"] = ""
    result["Reviewer Notes"] = ""
    result["Review Status"] = "Pending"
    result["Feedback ID"] = [f"FB-{i+1:04d}" for i in range(len(result))]
    result["Multiple-topic flag"] = result["Feedback"].apply(has_multiple_concerns)
    return result.reset_index(drop=True)


SESSION_COLUMNS = [
    "Feedback ID", "Feedback", "Cluster", "Suggested Topic",
    "Centroid similarity", "Low-confidence flag", "Multiple-topic flag",
    "Human Approved Topic", "Human Approved Topics (multiple allowed)", "Relevant?",
    "Reviewer Notes", "Review Status"
]


def ensure_session_data():
    if "analysis_data" not in st.session_state:
        st.session_state.analysis_data = pd.DataFrame(columns=SESSION_COLUMNS)


def masked_copy(data):
    """Copy of the data with personal details masked; used for every display and export."""
    safe = data.copy()
    if "Feedback" in safe.columns:
        safe["Feedback"] = safe["Feedback"].astype(str).apply(mask_personal_information)
    return safe.drop(columns=["feedback_text"], errors="ignore")


# ----------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------

def clean_and_vectorise(texts):
    cleaned = pd.Series(texts).dropna().astype(str).map(improved_preprocessing)
    cleaned = cleaned[cleaned.str.len() > 0].reset_index(drop=True)
    return cleaned, vectorizer.transform(cleaned)


def umass_coherence(cluster_id, X, number=8):
    """UMass coherence of a topic's top words over the given documents.

    For every pair of top words (higher-ranked word wj, lower-ranked wi):
        log( (documents containing both + 1) / documents containing wj )
    The average is reported. Closer to 0 = words appear together more often
    = more coherent topic. Very negative = words rarely co-occur.
    """
    vocab = {w: i for i, w in enumerate(vectorizer.get_feature_names_out())}
    words = [w for w in top_words(cluster_id, number) if w in vocab]
    present = (X[:, [vocab[w] for w in words]] > 0).toarray()
    scores = []
    for j, i in combinations(range(len(words)), 2):
        doc_freq_j = present[:, j].sum()
        if doc_freq_j == 0:
            continue
        both = (present[:, i] & present[:, j]).sum()
        scores.append(np.log((both + 1) / doc_freq_j))
    return float(np.mean(scores)) if scores else float("nan")


def k_selection_table(X, k_values=range(2, 9)):
    """Refit K-Means for several k on the current data: inertia (elbow) and silhouette."""
    rows = []
    for k in k_values:
        if k >= X.shape[0]:
            break
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({
            "k (number of themes)": k,
            "Inertia (elbow)": round(float(model.inertia_), 2),
            "Silhouette (cosine)": round(float(silhouette_score(X, model.labels_, metric="cosine")), 3)
        })
    return pd.DataFrame(rows)


def semester_stability(X1, X2, k):
    """Train one K-Means per semester, match topics, and compare them.

    - Topic matching: Hungarian algorithm on cosine similarity of cluster centres.
    - Top-word overlap: Jaccard similarity of the matched topics' top 8 words.
    - ARI: both semester models label the SAME combined set of comments; ARI
      measures how much the two labelings agree (1 = identical, 0 = random).
    """
    names = vectorizer.get_feature_names_out()
    m1 = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X1)
    m2 = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X2)
    c1 = m1.cluster_centers_ / np.linalg.norm(m1.cluster_centers_, axis=1, keepdims=True)
    c2 = m2.cluster_centers_ / np.linalg.norm(m2.cluster_centers_, axis=1, keepdims=True)
    sim = c1 @ c2.T
    rows_idx, cols_idx = linear_sum_assignment(-sim)
    matches = []
    for a, b in zip(rows_idx, cols_idx):
        w1 = set(names[np.argsort(m1.cluster_centers_[a])[::-1][:8]])
        w2 = set(names[np.argsort(m2.cluster_centers_[b])[::-1][:8]])
        matches.append({
            "Semester 1 topic words": ", ".join(sorted(w1)),
            "Matched Semester 2 topic words": ", ".join(sorted(w2)),
            "Centre similarity": round(float(sim[a, b]), 3),
            "Top-word overlap (Jaccard)": round(len(w1 & w2) / len(w1 | w2), 3)
        })
    from scipy.sparse import vstack
    combined = vstack([X1, X2])
    ari = adjusted_rand_score(m1.predict(combined), m2.predict(combined))
    return pd.DataFrame(matches), float(ari)


# ----------------------------------------------------------
# Department reporting
# ----------------------------------------------------------

# Which office receives each discovered theme. A merged theme goes to both owners.
DEPARTMENT_FOR_TOPIC = {
    "Canteen": "Campus Facilities (Food Services)",
    "Timetable": "Academic Office (Timetabling)",
    "Teaching / Laboratories": "Heads of Department + Lab In-charge",
    "Academic Routine / Practical Scheduling": "Academic Office + Lab In-charge",
    "Hostel": "Hostel Administration (Warden)"
}

# Anonymity rule: a theme with fewer comments than this shows counts only, no
# quotes, because a quote from a tiny group can identify the student.
MIN_GROUP_SIZE_FOR_QUOTES = 5


def department_report(data):
    rows = []
    total = len(data)
    for cid in range(kmeans.n_clusters):
        subset = data[data["Cluster"] == cid]
        count = len(subset)
        if count >= MIN_GROUP_SIZE_FOR_QUOTES:
            quotes = " | ".join(
                mask_personal_information(t)
                for t in representative_comments(data, cid, 3)["Feedback"]
            )
        elif count == 0:
            quotes = "No comments this period"
        else:
            quotes = f"Withheld: fewer than {MIN_GROUP_SIZE_FOR_QUOTES} comments (anonymity)"
        rows.append({
            "Theme": topic_name(cid),
            "Department / owner": DEPARTMENT_FOR_TOPIC.get(topic_name(cid), "Dean of Students"),
            "Comments": count,
            "Share %": round(count / total * 100, 1) if total else 0.0,
            "Top words": ", ".join(top_words(cid, 6)),
            "Representative comments (masked)": quotes,
            "Flagged for human check": int(subset["Low-confidence flag"].fillna(False).astype(bool).sum())
            if "Low-confidence flag" in subset else 0,
        })
    return pd.DataFrame(rows).sort_values("Comments", ascending=False)


ensure_session_data()


# ==========================================================
# SIDEBAR AND HEADER
# ==========================================================

st.sidebar.markdown("# 🎓 Feedback Lab")
st.sidebar.caption("UNIVERSITY FEEDBACK INTELLIGENCE")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview Dashboard",
        "Analyze Feedback",
        "Bulk CSV Analysis",
        "Topic Insights",
        "Human Review",
        "Model Evaluation",
        "Department Reports"
    ]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**MODEL DETAILS**")
st.sidebar.write("Algorithm: K-Means")
st.sidebar.write("Text features: TF-IDF")
st.sidebar.write(f"Clusters: {kmeans.n_clusters}")
st.sidebar.caption("Synthetic demonstration data. Results are illustrative.")

st.markdown("""
<div class="hero">
    <h1>🎓 Student Feedback Analyzer</h1>
    <p>Discover recurring themes in student feedback using unsupervised machine learning.</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Dataset disclosure: this project uses synthetic demonstration feedback. "
    "These are not real student responses or actual university opinions."
)
st.caption(
    "Privacy note: basic masking is applied to displayed/exported sample comments. "
    "It may not detect every name or identifier. Avoid uploading unnecessary personal data."
)


# ==========================================================
# OVERVIEW DASHBOARD
# ==========================================================

if page == "Overview Dashboard":
    data = st.session_state.analysis_data.copy()
    st.markdown('<div class="section-title">📊 Overview Dashboard</div>', unsafe_allow_html=True)

    if data.empty:
        st.warning("No feedback has been analyzed in this session. Upload a CSV in Bulk CSV Analysis or analyze an individual comment.")
        counts = pd.Series(0, index=range(kmeans.n_clusters), dtype=int)
    else:
        counts = data["Cluster"].value_counts().reindex(
            range(kmeans.n_clusters), fill_value=0
        )

    total = len(data)
    represented = int((counts > 0).sum())
    review_done = int((data["Review Status"] == "Reviewed").sum()) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Feedback analyzed", f"{total:,}")
    c2.metric("Discovered clusters", kmeans.n_clusters)
    c3.metric("Clusters represented", represented)
    c4.metric("Reviews completed", f"{review_done:,}")

    st.markdown('<div class="section-title">Feedback distribution</div>', unsafe_allow_html=True)
    chart_data = pd.DataFrame({
        "Cluster": [f"{i} — {topic_name(i)}" for i in range(kmeans.n_clusters)],
        "Comments": counts.values
    })

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(chart_data["Cluster"], chart_data["Comments"])
        ax.set_xlabel("Number of comments")
        ax.set_title("Comments by discovered cluster")
        ax.grid(axis="x", alpha=.25)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        nonzero = chart_data[chart_data["Comments"] > 0]
        if not nonzero.empty:
            ax.pie(nonzero["Comments"], labels=nonzero["Cluster"],
                   autopct="%1.1f%%", startangle=90)
            ax.set_title("Share of analyzed feedback")
        else:
            ax.text(.5, .5, "No analyzed feedback yet", ha="center", va="center")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown('<div class="section-title">Required topic summary</div>', unsafe_allow_html=True)
    summary = build_summary(data) if not data.empty else pd.DataFrame({
        "Theme Name": [topic_name(i) for i in range(kmeans.n_clusters)],
        "Top Words": [", ".join(top_words(i, 8)) for i in range(kmeans.n_clusters)],
        "Number of Comments": [0] * kmeans.n_clusters,
        "Sample Comment": ["No comments uploaded yet"] * kmeans.n_clusters
    })
    st.dataframe(summary, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ Download topic summary CSV",
        summary.to_csv(index=False).encode("utf-8"),
        "topic_summary.csv",
        "text/csv",
        width="stretch"
    )

    st.markdown('<div class="section-title">How the model works</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.markdown("**1. Text preprocessing**\n\nClean and standardize feedback.")
    b.markdown("**2. TF-IDF**\n\nConvert text into numerical features.")
    c.markdown("**3. K-Means**\n\nGroup comments with similar feature patterns.")

    with st.expander("Unsupervised vs supervised text analysis"):
        st.markdown(
            "- **Supervised** (e.g. a classifier): needs thousands of comments already "
            "labelled by people (Hostel, Canteen, ...) and can only predict those fixed labels.\n"
            "- **Unsupervised** (this app, K-Means): needs **no labels**. It groups comments "
            "that use similar words and lets new, unexpected themes appear.\n"
            "- We use unsupervised clustering because the university has no labelled feedback "
            "and does not want predefined categories. Once themes are confirmed by reviewers, "
            "the approved labels could later train a supervised model."
        )
    with st.expander("Why topic labels need human interpretation"):
        st.markdown(
            "K-Means outputs only cluster numbers (0-4) and their top words. A person must read "
            "the top words and representative comments to name a theme. Example: cluster 2's "
            "words *sessions, lab, lectures, practical* mix teaching and labs, so a reviewer "
            "named it 'Teaching / Laboratories' and routes it to two owners."
        )
    with st.expander("How multiple topics in one comment are handled"):
        st.markdown(
            "K-Means gives each comment exactly one cluster. Comments containing 'but', "
            "'however', ';' or several sentences are flagged, split into parts, and each part is "
            "classified separately. Reviewers can then record several approved topics "
            "(separated by ';') on the Human Review page."
        )


# ==========================================================
# INDIVIDUAL FEEDBACK
# ==========================================================

elif page == "Analyze Feedback":
    st.markdown('<div class="section-title">✍️ Analyze Individual Feedback</div>', unsafe_allow_html=True)
    feedback = st.text_area(
        "Enter feedback",
        height=170,
        placeholder="Example: The hostel rooms need better ventilation..."
    )

    if st.button("✨ Analyze Feedback", width="stretch"):
        cid = predict_cluster(feedback)
        if cid is None:
            st.warning("Enter meaningful feedback before analyzing.")
        else:
            similarity = centroid_similarity(feedback)
            low_confidence = similarity < LOW_CONFIDENCE_THRESHOLD
            st.success("Feedback analyzed.")
            st.markdown(f"### Suggested topic: {topic_name(cid)}")
            st.write(f"**Cluster ID:** {cid}  |  **Similarity to topic centre:** {similarity:.2f}")
            if low_confidence:
                st.error(
                    f"Low confidence (similarity below {LOW_CONFIDENCE_THRESHOLD}). This comment "
                    "shares almost no words with any known theme. It may be a new topic "
                    "(e.g. library, transport) and must be checked by a human."
                )
            st.write("**Preprocessed text:**")
            st.code(improved_preprocessing(feedback))
            st.warning(
                "This is a suggested single-cluster assignment. "
                "Overlapping or multiple-topic comments should be checked by a human reviewer."
            )
            if has_multiple_concerns(feedback):
                st.warning("Possible multiple-topic feedback detected. Review the separated concerns below.")
                st.dataframe(pd.DataFrame(split_and_predict_topics(feedback)), width="stretch", hide_index=True)
            new_row = pd.DataFrame([{
                "Feedback ID": f"FB-{len(st.session_state.analysis_data)+1:04d}",
                "Feedback": feedback,
                "Cluster": cid,
                "Suggested Topic": topic_name(cid),
                "Centroid similarity": round(similarity, 3),
                "Low-confidence flag": low_confidence,
                "Multiple-topic flag": has_multiple_concerns(feedback),
                "Human Approved Topic": "",
                "Human Approved Topics (multiple allowed)": "",
                "Relevant?": "",
                "Reviewer Notes": "",
                "Review Status": "Pending"
            }])
            st.session_state.analysis_data = pd.concat(
                [st.session_state.analysis_data, new_row],
                ignore_index=True
            )


# ==========================================================
# BULK CSV ANALYSIS
# ==========================================================

elif page == "Bulk CSV Analysis":
    st.markdown('<div class="section-title">📂 Bulk CSV Analysis</div>', unsafe_allow_html=True)
    st.write("Upload a CSV file containing a column named `feedback_text`.")
    uploaded = st.file_uploader("Choose a feedback CSV", type=["csv"])

    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            if "feedback_text" not in raw.columns:
                st.error("The uploaded CSV needs a 'feedback_text' column.")
            else:
                analyzed = prepare_feedback_data(raw)
                if analyzed.empty:
                    st.warning("No non-empty feedback comments were found.")
                else:
                    st.session_state.analysis_data = analyzed
                    st.success(f"Successfully analyzed {len(analyzed)} comments.")
                    x1, x2, x3, x4 = st.columns(4)
                    x1.metric("Processed comments", len(analyzed))
                    x2.metric("Clusters represented", analyzed["Cluster"].nunique())
                    x3.metric("Low-confidence (check)", int(analyzed["Low-confidence flag"].sum()))
                    x4.metric("Multiple-topic flags", int(analyzed["Multiple-topic flag"].sum()))

                    # Show only our working columns, with personal details masked.
                    display = masked_copy(analyzed[SESSION_COLUMNS])
                    st.dataframe(display, width="stretch", hide_index=True)

                    summary = build_summary(analyzed)
                    st.markdown("### Required topic summary")
                    st.dataframe(summary, width="stretch", hide_index=True)

                    # Export is masked too (previously the raw, unmasked text was exported).
                    st.download_button(
                        "⬇️ Download analyzed feedback (masked)",
                        display.to_csv(index=False).encode("utf-8"),
                        "student_feedback_analysis.csv",
                        "text/csv",
                        width="stretch"
                    )

                    fig, ax = plt.subplots(figsize=(9, 4))
                    counts = analyzed["Suggested Topic"].value_counts()
                    counts.plot(kind="bar", ax=ax)
                    ax.set_title("Feedback by discovered topic")
                    ax.set_xlabel("Suggested topic")
                    ax.set_ylabel("Number of comments")
                    ax.tick_params(axis="x", rotation=25)
                    ax.grid(axis="y", alpha=.25)
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
        except Exception as exc:
            st.error("The CSV could not be processed.")
            st.code(str(exc))


# ==========================================================
# TOPIC INSIGHTS
# ==========================================================

elif page == "Topic Insights":
    st.markdown('<div class="section-title">🔎 Topic Insights</div>', unsafe_allow_html=True)
    cid = st.selectbox(
        "Select a cluster",
        range(kmeans.n_clusters),
        format_func=lambda value: f"Cluster {value} — {topic_name(value)}"
    )
    st.subheader(topic_name(cid))
    st.write("**Top words from the cluster centre**")
    words = top_words(cid, 12)
    cols = st.columns(4)
    for index, word in enumerate(words):
        cols[index % 4].info(word)

    data = st.session_state.analysis_data
    examples = data[data["Cluster"] == cid] if not data.empty else data
    st.metric("Comments in this cluster in the current session", len(examples))
    if not examples.empty:
        st.markdown("**Representative comments** (most typical first: closest to the cluster centre)")
        for comment in representative_comments(data, cid, 8)["Feedback"]:
            st.write("• " + mask_personal_information(comment))
    st.warning(
        "Top words help interpret a cluster. They do not prove that every comment "
        "in that cluster has exactly the same topic."
    )


# ==========================================================
# HUMAN REVIEW WORKFLOW
# ==========================================================

elif page == "Human Review":
    st.markdown('<div class="section-title">🧑‍⚖️ Human-in-the-Loop Review</div>', unsafe_allow_html=True)
    st.write(
        "A human reviewer checks representative comments, approves or corrects "
        "the model's suggested topic, and records notes. No review is marked complete automatically."
    )

    data = st.session_state.analysis_data.copy()

    st.markdown("### Step 1 — Create a review sheet")
    if data.empty:
        st.warning("Analyze a comment or upload a CSV first. The review sheet is created from analyzed comments.")
    else:
        # Ensure all review columns exist before building the downloadable sheet.
        # Older session data may not contain the newer multiple-topic field.
        review_defaults = {
            "Feedback ID": "",
            "Human Approved Topic": "",
            "Human Approved Topics (multiple allowed)": "",
            "Relevant?": "",
            "Reviewer Notes": "",
            "Review Status": "Pending",
        }
        for column, default_value in review_defaults.items():
            if column not in data.columns:
                data[column] = default_value

        # Choose up to five representative (most typical) comments from each cluster,
        # plus every low-confidence comment, because those most need a human.
        representative = pd.concat(
            [representative_comments(data, cid, 5) for cid in range(kmeans.n_clusters)]
            + [data[data.get("Low-confidence flag", pd.Series(False, index=data.index)).fillna(False).astype(bool)]]
        ).drop_duplicates(subset="Feedback ID").copy()
        review_columns = [
            "Feedback ID", "Cluster", "Suggested Topic", "Feedback",
            "Human Approved Topic", "Human Approved Topics (multiple allowed)", "Relevant?",
            "Reviewer Notes", "Review Status"
        ]
        review_template = representative[review_columns].copy()
        review_template["Feedback"] = review_template["Feedback"].apply(mask_personal_information)

        st.caption(
            f"Representative sample: {len(review_template)} comments "
            f"(up to 5 most typical per cluster, plus all low-confidence comments)."
        )
        st.dataframe(review_template, width="stretch", hide_index=True)

        st.download_button(
            "⬇️ Download blank human-review sheet",
            review_template.to_csv(index=False).encode("utf-8"),
            "human_review_sheet.csv",
            "text/csv",
            width="stretch"
        )

        st.markdown("### Step 2 — Complete the review")
        st.info("For a mixed-topic comment, enter more than one approved topic in the Human Approved Topics (multiple allowed) column, separated by semicolons. The original K-Means prediction remains single-label.")
        st.write(
            "Download the sheet, fill in Human Approved Topic, Relevant? "
            "(Relevant / Not Relevant), Reviewer Notes and Review Status "
            "(Reviewed / Pending), then upload the completed CSV below."
        )
        review_upload = st.file_uploader(
            "Upload completed human-review CSV",
            type=["csv"],
            key="review_upload"
        )

        if review_upload is not None:
            try:
                reviewed = pd.read_csv(review_upload).fillna("")
                required_review_cols = [
                    "Feedback ID", "Cluster", "Suggested Topic", "Feedback",
                    "Human Approved Topic", "Relevant?", "Reviewer Notes", "Review Status"
                ]
                missing = [col for col in required_review_cols if col not in reviewed.columns]
                if missing:
                    st.error("Review file is missing columns: " + ", ".join(missing))
                else:
                    # Backward compatibility: older review sheets did not have this field.
                    if "Human Approved Topics (multiple allowed)" not in reviewed.columns:
                        reviewed["Human Approved Topics (multiple allowed)"] = reviewed["Human Approved Topic"]
                    allowed_topics = list(cluster_names.values())
                    reviewed["Review Status"] = reviewed["Review Status"].astype(str).str.strip()
                    reviewed["Relevant?"] = reviewed["Relevant?"].astype(str).str.strip()
                    reviewed["Human Approved Topic"] = reviewed["Human Approved Topic"].astype(str).str.strip()

                    invalid_topics = reviewed[
                        (reviewed["Human Approved Topic"] != "") &
                        (~reviewed["Human Approved Topic"].isin(allowed_topics))
                    ]
                    if not invalid_topics.empty:
                        st.error(
                            "Some Human Approved Topic values do not match the known topic names. "
                            "Use one of: " + ", ".join(allowed_topics)
                        )
                    else:
                        completed = reviewed[
                            (reviewed["Review Status"].str.lower() == "reviewed") &
                            (reviewed["Relevant?"].str.lower().isin(["relevant", "not relevant"])) &
                            (reviewed["Human Approved Topic"] != "")
                        ].copy()

                        st.markdown("### Step 3 — Review results")
                        total_reviewed = len(completed)
                        if total_reviewed == 0:
                            st.warning("No completed review decisions found. Review status remains Pending.")
                        else:
                            approved_count = (
                                completed["Human Approved Topic"].str.casefold()
                                == completed["Suggested Topic"].str.casefold()
                            ).sum()
                            approval_rate = approved_count / total_reviewed * 100

                            r1, r2, r3 = st.columns(3)
                            r1.metric("Completed reviews", total_reviewed)
                            r2.metric("Topic approvals", f"{approval_rate:.1f}%")
                            r3.metric("Needs correction", int(total_reviewed - approved_count))

                            st.caption(
                                "Topic approval percentage = completed reviews where the human-approved "
                                "topic exactly matches the model-suggested topic. This is a reviewer-based "
                                "measure, not model accuracy."
                            )

                        st.dataframe(masked_copy(reviewed), width="stretch", hide_index=True)

                        if st.button("💾 Use these reviewed records in this session", width="stretch"):
                            # Update records by feedback text and cluster; never mark unreviewed rows as reviewed.
                            current = st.session_state.analysis_data.copy()
                            for _, review_row in reviewed.iterrows():
                                mask = (current["Feedback ID"].astype(str) == str(review_row["Feedback ID"]))
                                if mask.any():
                                    idx = current[mask].index[0]
                                    current.loc[idx, "Human Approved Topic"] = review_row["Human Approved Topic"]
                                    if "Human Approved Topics (multiple allowed)" in review_row.index:
                                        current.loc[idx, "Human Approved Topics (multiple allowed)"] = review_row["Human Approved Topics (multiple allowed)"]
                                    current.loc[idx, "Relevant?"] = review_row["Relevant?"]
                                    current.loc[idx, "Reviewer Notes"] = review_row["Reviewer Notes"]
                                    current.loc[idx, "Review Status"] = review_row["Review Status"]
                            st.session_state.analysis_data = current
                            st.success("Reviewed decisions have been applied to matching comments in this session.")

                        st.download_button(
                            "⬇️ Download reviewed results",
                            masked_copy(reviewed).to_csv(index=False).encode("utf-8"),
                            "completed_human_review.csv",
                            "text/csv",
                            width="stretch"
                        )

                        ambiguous = reviewed[
                            (reviewed["Review Status"].str.lower() == "reviewed") &
                            (
                                (reviewed["Relevant?"].str.lower() == "not relevant") |
                                (
                                    reviewed["Human Approved Topic"].str.casefold()
                                    != reviewed["Suggested Topic"].str.casefold()
                                )
                            )
                        ]
                        st.markdown("### Incorrect or ambiguous assignments")
                        if ambiguous.empty:
                            st.write("No corrections or not-relevant decisions were recorded in this uploaded review.")
                        else:
                            st.dataframe(
                                ambiguous[[
                                    "Cluster", "Suggested Topic", "Human Approved Topic",
                                    "Relevant?", "Reviewer Notes"
                                ]],
                                width="stretch",
                                hide_index=True
                            )
            except Exception as exc:
                st.error("Could not read the review file.")
                st.code(str(exc))

        st.markdown("### Current review status")
        current = st.session_state.analysis_data
        if not current.empty:
            reviewed_count = int((current["Review Status"] == "Reviewed").sum())
            pending_count = len(current) - reviewed_count
            q1, q2 = st.columns(2)
            q1.metric("Reviewed", reviewed_count)
            q2.metric("Pending", pending_count)
            st.caption("Review decisions are held in the current app session. Download the completed review CSV to keep a copy.")



# ==========================================================
# MODEL EVALUATION AND COHERENCE
# ==========================================================

elif page == "Model Evaluation":
    st.markdown('<div class="section-title">📈 Model Evaluation</div>', unsafe_allow_html=True)
    st.write(
        "Three complementary checks: (1) automatic coherence and separation scores, "
        "(2) human review of top words and representative comments, and "
        "(3) stability of the themes across two semesters."
    )
    data = st.session_state.analysis_data.copy()
    counts = (data["Cluster"].value_counts().reindex(range(kmeans.n_clusters), fill_value=0)
              if not data.empty else pd.Series(0, index=range(kmeans.n_clusters)))

    # ---------- 1. Cluster representation + automatic coherence ----------
    st.subheader("1. Cluster representation and topic coherence (automatic)")
    if data.empty or len(data) < 10:
        st.warning("Upload at least 10 comments in Bulk CSV Analysis to calculate coherence and silhouette scores.")
        X_current = None
    else:
        _, X_current = clean_and_vectorise(data["Feedback"])
    eval_rows = []
    for cid in range(kmeans.n_clusters):
        eval_rows.append({
            "Cluster": cid,
            "Suggested topic": topic_name(cid),
            "Top words": ", ".join(top_words(cid, 8)),
            "Comments in current session": int(counts.loc[cid]),
            "UMass coherence": round(umass_coherence(cid, X_current), 3) if X_current is not None else None,
            "Status": "Represented" if counts.loc[cid] else "Not represented in this sample"
        })
    st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)
    st.caption(
        "UMass coherence: average of log((documents containing both words + 1) / documents containing "
        "the higher-ranked word) over all pairs of a topic's top 8 words. Scores nearer 0 mean the top "
        "words really appear together in comments (a coherent theme); very negative scores mean the "
        "words rarely co-occur (a mixed or weak theme)."
    )
    if X_current is not None:
        labels_now = kmeans.predict(X_current)
        if len(set(labels_now)) > 1:
            sil = silhouette_score(X_current, labels_now, metric="cosine")
            s1c, s2c = st.columns(2)
            s1c.metric("Silhouette score of saved model (current data)", f"{sil:.3f}")
            s2c.metric("Low-confidence comments", int(data["Low-confidence flag"].fillna(False).astype(bool).sum()))
            st.caption(
                "Silhouette ranges from -1 to 1: above 0 means comments are closer to their own theme "
                "than to the next one. Short text usually scores low (0.05-0.25), so it is used together "
                "with human review, never alone."
            )
    missing = [str(i) for i in range(kmeans.n_clusters) if counts.loc[i] == 0]
    if missing:
        st.warning("Cluster(s) " + ", ".join(missing) + " have zero comments in the CURRENT session/upload. "
                   "This does not prove the trained cluster is empty.")

    # ---------- 2. Choice of number of themes ----------
    st.subheader("2. Choosing the number of themes (k)")
    st.caption(
        "K-Means is refitted on the current comments for k = 2 to 8. Look for the 'elbow' where inertia "
        "stops falling quickly, and for a high silhouette. The final k must also give themes a human can "
        "name and a department can act on."
    )
    if X_current is not None and X_current.shape[0] >= 12:
        k_table = k_selection_table(X_current)
        st.dataframe(k_table, width="stretch", hide_index=True)
        fig, ax1 = plt.subplots(figsize=(8, 3.6))
        ax1.plot(k_table["k (number of themes)"], k_table["Inertia (elbow)"], marker="o", color="#3157b7")
        ax1.set_xlabel("k (number of themes)")
        ax1.set_ylabel("Inertia", color="#3157b7")
        ax2 = ax1.twinx()
        ax2.plot(k_table["k (number of themes)"], k_table["Silhouette (cosine)"], marker="s", color="#c2410c")
        ax2.set_ylabel("Silhouette", color="#c2410c")
        ax1.axvline(kmeans.n_clusters, color="grey", linestyle="--", alpha=.6)
        ax1.set_title(f"Elbow and silhouette (dashed line = saved model, k={kmeans.n_clusters})")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("Upload at least 12 comments to see the elbow and silhouette comparison.")

    # ---------- 3. Human coherence assessment ----------
    st.subheader("3. Topic coherence: human assessment")
    st.caption("Review whether the top words belong together and whether representative comments match the "
               "suggested topic. Complete this yourself; no score is pre-filled.")
    st.selectbox("Cluster to assess", range(kmeans.n_clusters), key="coherence_cluster",
                 format_func=lambda v: f"{v} — {topic_name(v)}")
    if not data.empty:
        for comment in representative_comments(data, int(st.session_state.coherence_cluster), 3)["Feedback"]:
            st.write("• " + mask_personal_information(comment))
    st.slider("How coherent are this cluster's top words and sample comments? (1 = mixed, 5 = one clear theme)",
              1, 5, 3, key="coherence_rating")
    st.text_area("Reason for your assessment", key="coherence_notes",
                 placeholder="Explain whether the words and representative comments describe one understandable theme.")
    if st.button("Save coherence assessment"):
        st.session_state.setdefault("coherence_reviews", {})[int(st.session_state.coherence_cluster)] = {
            "rating": int(st.session_state.coherence_rating), "notes": st.session_state.coherence_notes}
        st.success("Your qualitative assessment has been saved for this app session.")
    if st.session_state.get("coherence_reviews"):
        coherence_table = pd.DataFrame([{"Cluster": cid, "Topic": topic_name(cid), **vals}
                                        for cid, vals in st.session_state.coherence_reviews.items()])
        st.dataframe(coherence_table, width="stretch", hide_index=True)
        st.download_button("Download coherence assessment", coherence_table.to_csv(index=False).encode("utf-8"),
                           "coherence_assessment.csv", "text/csv")

    # ---------- 4. Stability across semesters ----------
    st.subheader("4. Stability across semesters")
    st.caption(
        "Upload one CSV per semester (column feedback_text). Sample files are in the sample_data folder. "
        "A separate K-Means model is trained on each semester, topics are matched, and we check whether the "
        "same themes come back."
    )
    s1 = st.file_uploader("Semester 1 CSV", type=["csv"], key="sem1")
    s2 = st.file_uploader("Semester 2 CSV", type=["csv"], key="sem2")
    if s1 is not None and s2 is not None:
        try:
            d1, d2 = pd.read_csv(s1), pd.read_csv(s2)
            if "feedback_text" not in d1 or "feedback_text" not in d2:
                st.error("Both files must contain feedback_text.")
            else:
                # Same saved vocabulary (transform only) so both semesters use identical features.
                t1, X1 = clean_and_vectorise(d1["feedback_text"])
                t2, X2 = clean_and_vectorise(d2["feedback_text"])
                if len(t1) < 10 or len(t2) < 10:
                    st.error("Each semester needs at least 10 non-empty comments.")
                else:
                    # (a) Theme share per semester using the saved model.
                    dist = pd.DataFrame({
                        "Semester 1 %": pd.Series(kmeans.predict(X1)).value_counts(normalize=True) * 100,
                        "Semester 2 %": pd.Series(kmeans.predict(X2)).value_counts(normalize=True) * 100
                    }).reindex(range(kmeans.n_clusters), fill_value=0).fillna(0).round(1)
                    dist["Change (points)"] = (dist["Semester 2 %"] - dist["Semester 1 %"]).round(1)
                    dist.index = [topic_name(i) for i in dist.index]
                    st.markdown("**(a) Theme share per semester (saved model)**")
                    st.dataframe(dist, width="stretch")
                    st.bar_chart(dist[["Semester 1 %", "Semester 2 %"]])

                    # (b) Retrain per semester and compare the discovered themes.
                    matches, ari = semester_stability(X1, X2, kmeans.n_clusters)
                    st.markdown("**(b) Themes rediscovered when each semester is clustered separately**")
                    st.dataframe(matches, width="stretch", hide_index=True)
                    m1c, m2c = st.columns(2)
                    m1c.metric("ARI between semester models", f"{ari:.3f}")
                    m2c.metric("Average top-word overlap", f"{matches['Top-word overlap (Jaccard)'].mean():.2f}")
                    st.caption(
                        "ARI (Adjusted Rand Index): both semester models label the same combined comments; "
                        "1 = identical grouping, 0 = no better than chance. Rule of thumb used in this "
                        "project: ARI ≥ 0.6 and overlap ≥ 0.4 = stable; below that, review the themes by hand "
                        "before reporting trends."
                    )
        except Exception as exc:
            st.error("Could not compare semester files.")
            st.code(str(exc))
    st.caption("Earlier resampling test (80% random samples of the synthetic training set): average ARI 0.2306, "
               "i.e. low stability inside one dataset. See the report for discussion.")


# ==========================================================
# DEPARTMENT REPORTS (DECISION + ACTION TRACKING)
# ==========================================================

elif page == "Department Reports":
    st.markdown('<div class="section-title">🏛️ Department Reports</div>', unsafe_allow_html=True)
    st.write(
        "Each theme is routed to the office that can act on it, with its size, top words and up to three "
        "representative (masked) comments. Departments receive only this aggregated view, never the raw file."
    )
    data = st.session_state.analysis_data.copy()
    if data.empty:
        st.warning("Analyze feedback first (Bulk CSV Analysis).")
    else:
        report = department_report(data)
        st.dataframe(report, width="stretch", hide_index=True)
        st.caption(
            f"Anonymity rules: names, e-mails, phone numbers and roll numbers are masked; themes with fewer than "
            f"{MIN_GROUP_SIZE_FOR_QUOTES} comments show counts only; raw comments and Feedback IDs are not shared."
        )

        st.markdown("### Action tracking")
        if "department_actions" not in st.session_state:
            st.session_state.department_actions = pd.DataFrame({
                "Theme": [topic_name(c) for c in range(kmeans.n_clusters)],
                "Department / owner": [DEPARTMENT_FOR_TOPIC.get(topic_name(c), "Dean of Students")
                                       for c in range(kmeans.n_clusters)],
                "Action agreed": [""] * kmeans.n_clusters,
                "Status": ["Not started"] * kmeans.n_clusters,
                "Due date": [""] * kmeans.n_clusters,
                "Update to students (you said, we did)": [""] * kmeans.n_clusters,
            })
        edited = st.data_editor(
            st.session_state.department_actions,
            width="stretch", hide_index=True, key="action_editor",
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    options=["Not started", "In progress", "Done", "Not actionable"]),
                "Theme": st.column_config.TextColumn(disabled=True),
            },
        )
        st.session_state.department_actions = edited
        a1, a2, a3 = st.columns(3)
        a1.metric("Actions done", int((edited["Status"] == "Done").sum()))
        a2.metric("In progress", int((edited["Status"] == "In progress").sum()))
        a3.metric("Not started", int((edited["Status"] == "Not started").sum()))

        full_report = report.merge(edited.drop(columns=["Department / owner"]), on="Theme", how="left")
        st.download_button(
            "⬇️ Download department report with actions (CSV)",
            full_report.to_csv(index=False).encode("utf-8"),
            "department_report.csv", "text/csv", width="stretch"
        )
        st.caption("Action status is kept for this session only. Download the CSV to keep a record.")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")
st.caption("Student Feedback Topic Discovery | TF-IDF | K-Means Clustering | Streamlit")
