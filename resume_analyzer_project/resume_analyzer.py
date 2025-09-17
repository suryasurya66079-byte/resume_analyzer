# resume_analyzer.py
# AI-Powered Resume Analyzer for Job Matching
# Run: python resume_analyzer.py

import os
import subprocess
import sys

# ---------- Auto Install Packages if Missing ----------
def install_package(package):
    try:
        __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

for pkg in ["spacy", "scikit-learn", "PyPDF2"]:
    install_package(pkg)

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

# Load spaCy model (download if not available)
try:
    nlp = spacy.load("en_core_web_sm")
except:
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


# ---------- Functions ----------
def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file"""
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


def extract_keywords(text):
    """Extract important keywords from text"""
    doc = nlp(text.lower())
    return list(set([token.text for token in doc if token.pos_ in ["NOUN", "PROPN"]]))


def match_resume_job(resume_text, job_desc):
    """Compare resume with job description"""
    resume_keywords = extract_keywords(resume_text)
    job_keywords = extract_keywords(job_desc)

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(
        [" ".join(resume_keywords), " ".join(job_keywords)]
    )

    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    missing_skills = [kw for kw in job_keywords if kw not in resume_keywords]

    return round(similarity * 100, 2), missing_skills


# ---------- Main Run ----------
if __name__ == "__main__":
    print("\n=== AI Resume Analyzer ===")
    choice = input("Do you want to upload a resume PDF? (y/n): ").strip().lower()

    if choice == "y":
        pdf_path = input("Enter PDF file path: ").strip()
        resume_text = extract_text_from_pdf(pdf_path)
    else:
        resume_text = input("Paste your resume text here:\n")

    job_desc = input("\nPaste the Job Description here:\n")

    score, missing = match_resume_job(resume_text, job_desc)

    print("\n✅ Resume–Job Match Score:", score, "%")
    print("❌ Missing Skills:", missing if missing else "None")
