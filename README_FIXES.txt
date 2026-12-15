STUDENT FEEDBACK ANALYZER — Case Study 47 (Student Feedback Topic Discovery)

Contents:
- app.py: Streamlit app (TF-IDF + K-Means topic discovery)
- requirements.txt: dependencies (scikit-learn pinned to 1.6.1 to match saved model artifacts)
- student_feedback_model/: saved TF-IDF vectorizer, K-Means model (k=5), cluster names
- sample_data/semester1_feedback.csv, semester2_feedback.csv: SYNTHETIC demo feedback
  (100 comments each, incl. mixed-topic and off-topic comments) for testing every page
- Solution_Report_Student_Feedback_Topic_Discovery.pdf: the written solution report (10 pages)
- Presentation_Student_Feedback_Topic_Discovery.pptx: 12-slide deck for a non-technical audience, with speaker notes

Run:
1. python3 -m pip install -r requirements.txt
2. streamlit run app.py
3. Bulk CSV Analysis -> upload sample_data/semester1_feedback.csv
4. Model Evaluation -> upload both semester files for the stability check

Pages and the requirement each one covers:
- Overview Dashboard: summary table (theme, top words, count, sample comment) +
  explanations of unsupervised vs supervised, human labelling, multiple topics
- Analyze Feedback: single comment -> topic, similarity to topic centre,
  low-confidence warning, multiple-topic split
- Bulk CSV Analysis: whole file, masked table, masked CSV export, summary table
- Topic Insights: top words + most typical comments per theme
- Human Review: review sheet (5 most typical per theme + all low-confidence),
  upload completed sheet, approval rate, corrections
- Model Evaluation: UMass coherence, silhouette, elbow/silhouette chart for k,
  human coherence rating, semester stability (theme share, retrain per semester,
  topic matching, top-word overlap, ARI)
- Department Reports: theme -> department routing, masked representative
  comments, anonymity rule (min 5 comments for quotes), action tracking table,
  CSV download

Changes in this version (2026-12-15):
- PRIVACY FIX: "Download analyzed feedback" now exports masked text (it exported raw text before).
  Reviewed-sheet display/export is masked too. Masking now also covers "my name is X" and
  titled names (Prof./Dr./Mr./Ms. X).
- Sample comment and representative comments = most typical (closest to cluster centre),
  not simply the first row.
- Low-confidence flag: comments with cosine similarity < 0.10 to every cluster centre
  (e.g. library, parking, transport) are flagged for human review instead of trusted.
- Automatic topic coherence (UMass) and silhouette score added.
- Choice of k: elbow + silhouette for k = 2..8 on the uploaded data.
- Real semester stability: one K-Means per semester, Hungarian topic matching,
  top-word Jaccard overlap and ARI.
- Department Reports page restored, with anonymity rule and action tracking.
- Replaced deprecated use_container_width with width="stretch" (needs streamlit >= 1.50).

Important limitations:
- No real student data was supplied; all data is synthetic and results are illustrative.
- Session edits (reviews, action status) are not a permanent database. Download CSVs to keep them.
- Automatic masking is partial and cannot guarantee removal of every identity.
