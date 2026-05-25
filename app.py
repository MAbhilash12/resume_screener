import streamlit as st
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.matching.skill_matcher import skill_matching
from src.utils.pdf_extractor import extract_text_from_pdf

st.title("📄 AI Resume Screening System")

# Upload PDF
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

# Job Description input
jd_text = st.text_area("Paste Job Description")

skills_list = ["python", "machine learning", "sql", "java", "html", "css", "deep learning"]

if st.button("Analyze"):
    if uploaded_file is not None and jd_text != "":
        
        # Extract text from PDF
        resume_text = extract_text_from_pdf(uploaded_file)

        pipeline = PredictionPipeline()
        role, score = pipeline.predict(resume_text, jd_text)

        skill_percent, matched, missing = skill_matching(resume_text, jd_text, skills_list)

        st.subheader("Results")

        st.write(f"🎯 Predicted Role: {role}")
        st.write(f"📊 Match Score: {score:.2f}%")
        st.write(f"🧠 Skill Match: {skill_percent:.2f}%")
        st.write(f"✅ Matched Skills: {matched}")
        #st.write(f"❌ Missing Skills: {missing}")

    else:
        st.warning("Please upload resume and enter job description")