from fastapi import FastAPI, UploadFile, File, Form
from typing import List
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# Load embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract PDF Text

def extract_text(file):

    reader = PdfReader(file)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# Calculate Similarity

def calculate_similarity(jd_text, resume_text):

    jd_embedding = model.encode([jd_text])

    resume_embedding = model.encode([resume_text])

    similarity = cosine_similarity(
        jd_embedding,
        resume_embedding
    )[0][0]

    return float(round(float(similarity) * 100, 2))


# Analyze API

@app.post("/analyze")
async def analyze(
    jd: str = Form(...),
    files: List[UploadFile] = File(...)
):

    results = []

    for file in files:

        resume_text = extract_text(file.file)

        score = calculate_similarity(
            jd,
            resume_text
        )

        results.append({
            "candidate": file.filename,
            "match_percentage": score
        })

    # Sort highest matches first
    results.sort(
        key=lambda x: x["match_percentage"],
        reverse=True
    )

    return {
        "total_candidates": len(results),
        "results": results
    }