import os
import re
from pypdf import PdfReader   


# Extract text from PDF
def extract_text_from_pdf(pdf_path):
    text = ""

    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            text += page.extract_text() or ""

    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")

    return text.lower()


# Clean text

def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# Load JD skills
def load_jd_skills(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().lower()

    skills = [skill.strip() for skill in content.replace("\n", ",").split(",")]
    return [s for s in skills if s]


# Match skills

def match_skills(resume_text, jd_skills):
    resume_text = clean_text(resume_text)

    found = []
    missing = []

    for skill in jd_skills:
        skill_clean = skill.lower().strip()

        if re.search(r"\b" + re.escape(skill_clean) + r"\b", resume_text):
            found.append(skill_clean)
        else:
            missing.append(skill_clean)

    return found, missing


# Generate report

def generate_report(resume_folder, jd_file, output_file):
    jd_skills = load_jd_skills(jd_file)

    with open(output_file, "w", encoding="utf-8") as report:

        report.write("RESUME SKILL GAP ANALYSIS REPORT\n")
        report.write("=" * 60 + "\n\n")

        for file in os.listdir(resume_folder):
            if file.endswith(".pdf"):
                path = os.path.join(resume_folder, file)

                resume_text = extract_text_from_pdf(path)
                found, missing = match_skills(resume_text, jd_skills)

                match_percent = round((len(found) / len(jd_skills)) * 100, 2)

                report.write(f"Candidate: {file}\n")
                report.write(f"Match Percentage: {match_percent}%\n\n")

                report.write("Matched Skills:\n")
                report.write(", ".join(found) if found else "None")
                report.write("\n\n")

                report.write("Missing Skills:\n")
                report.write(", ".join(missing) if missing else "None")
                report.write("\n")

                report.write("-" * 60 + "\n\n")

    print(f"Report generated successfully: {output_file}")



# Run

if __name__ == "__main__":
    generate_report(".", "jd.txt", "report.txt")