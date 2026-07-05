import streamlit as st
from sentence_transformers import SentenceTransformer, util
from pypdf import PdfReader
import io

# --------------------------------------------------
# CONFIG & THEME SETUP
# --------------------------------------------------
st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="💼",
    layout="centered"
)

# Load lightweight, highly accurate Hugging Face model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Helper function to extract text directly from uploaded PDFs
def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = PdfReader(io.BytesIO(uploaded_file.read()))
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception:
        return ""

# Helper function to guess candidate name from resume content
def extract_candidate_name(resume_text, fallback_name):
    lines = [line.strip() for line in resume_text.split("\n") if line.strip()]
    if lines:
        first_line = lines[0]
        # Sanity check: real names are short, not full paragraphs
        if 2 <= len(first_line) <= 50:
            return first_line
    return fallback_name

# --------------------------------------------------
# PREMIUM CLEAN DARK CSS WITH PERFECTLY MATCHED BUTTON COLORS
# --------------------------------------------------
st.markdown("""
<style>
/* Solid Sleek Dark Background */
.stApp {
    background-color: #0F111A;
}

/* Global Typography Color Fix */
html, body, [class*="css"], .stMarkdown, p, h1, h2, h3, h4, h5, h6, label {
    color: #F3F4F6 !important;
}

/* Elegant Corporate Title */
.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: 700;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, #A5B4FC, #C084FC);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 30px;
}

/* Section Header styling */
.section-header {
    margin-top: 25px;
    margin-bottom: 5px;
    font-size: 18px;
    font-weight: 600;
    color: #C084FC !important;
}

/* Premium File Uploader Container Fix */
div[data-testid="stFileUploader"] {
    background-color: #1E2235 !important;
    border: 1px solid #374151 !important;
    border-radius: 8px !important;
    padding: 10px !important;
}

/* TARGET THE INNER BROWSE BUTTON: Matches the Analyze button perfectly */
div[data-testid="stFileUploader"] button[data-testid="baseButton-secondary"] {
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 6px 16px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3) !important;
    transition: all 0.3s ease-in-out !important;
}

/* Hover State for the Inner Browse Button */
div[data-testid="stFileUploader"] button[data-testid="baseButton-secondary"]:hover {
    background: linear-gradient(135deg, #6366F1, #9333EA) !important;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4) !important;
    transform: translateY(-1px) !important;
}

/* Premium Gradient Combo Color Analyze Button */
.stButton > button {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    height: 46px;
    width: 220px;
    font-size: 15px;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    transition: all 0.3s ease-in-out;
}

/* Hover Interactive States for Analyze Button */
.stButton > button:hover {
    background: linear-gradient(135deg, #6366F1, #9333EA);
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4);
    transform: translateY(-1px);
}

/* Expander Adjustments */
.streamlit-expanderHeader {
    background-color: #1E2235 !important;
    border: 1px solid #374151 !important;
    border-radius: 6px !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# APP FRONTEND INTERFACE
# --------------------------------------------------
st.markdown('<div class="main-title">Resume Analyzer</div>', unsafe_allow_html=True)

# 1. Job Description Upload Section
st.markdown('<div class="section-header">📥 Upload Job Description (PDF)</div>', unsafe_allow_html=True)
jd_file = st.file_uploader(
    "Choose JD File",
    type=["pdf"],
    key="jd_uploader",
    label_visibility="collapsed"
)

st.markdown("<div style='margin-bottom: 15px;'></div>", unsafe_allow_html=True)

# 2. Resumes Upload Section
st.markdown('<div class="section-header">📤 Upload Candidate Resumes (PDFs)</div>', unsafe_allow_html=True)
resume_files = st.file_uploader(
    "Choose Resume Files",
    type=["pdf"],
    accept_multiple_files=True,
    key="resume_uploader",
    label_visibility="collapsed"
)

st.markdown("<div style='margin-bottom: 35px;'></div>", unsafe_allow_html=True)

# 3. Action Trigger Layout Alignment
_, center_col, _ = st.columns([1, 1.5, 1])
with center_col:
    run_analysis = st.button("🚀 Analyze Resumes")

# --------------------------------------------------
# CORE COGNITIVE PIPELINE (BACKEND HUGGING FACE)
# --------------------------------------------------
if run_analysis:
    if not jd_file:
        st.error("Please upload the Job Description PDF to establish a reference profile.")
        st.stop()
        
    if not resume_files:
        st.error("Please upload at least one candidate resume to rank.")
        st.stop()

    with st.spinner("Processing semantics via Hugging Face Transformers..."):
        try:
            # Parse texts out of files
            jd_text = extract_text_from_pdf(jd_file)
            if not jd_text:
                st.error("Unable to parse text from the Job Description PDF.")
                st.stop()

            # Encode Job Description text to base tensor vector
            jd_vector = model.encode(jd_text, convert_to_tensor=True)
            scoring_matrix = []

            for resume in resume_files:
                resume_text = extract_text_from_pdf(resume)
                if not resume_text:
                    continue
                
                # Encode target resume text to compare matching dimensions
                resume_vector = model.encode(resume_text, convert_to_tensor=True)
                
                # Math calculations for absolute similarity mapping
                similarity = util.cos_sim(jd_vector, resume_vector).item()
                match_score = round(max(0.0, similarity * 100), 2)
                
                # Extract simple keyword mapping highlights for contextual detail view
                matched = []
                missing = []
                
                # Check for critical tech skills from common pools
                common_keywords = ["Python", "Java", "Django", "SQL", "Git", "AWS", "Docker", "Kubernetes", "React", "Flutter", "REST API", "Linux"]
                for word in common_keywords:
                    if word.lower() in jd_text.lower():
                        if word.lower() in resume_text.lower():
                            matched.append(word)
                        else:
                            missing.append(word)

                # Extract actual candidate name from resume content (fallback to filename)
                candidate_name = extract_candidate_name(resume_text, resume.name)

                scoring_matrix.append({
                    "name": candidate_name,
                    "score": match_score,
                    "matched": matched,
                    "missing": missing
                })

            if not scoring_matrix:
                st.error("Failed to parse text from candidate files.")
                st.stop()

            # Dynamic matrix sorting from peak matching downward
            scoring_matrix.sort(key=lambda x: x["score"], reverse=True)
            top_candidate = scoring_matrix[0]

            st.markdown("<br><hr>", unsafe_allow_html=True)
            
            # Winner Announcement Panel
            st.success(f"🏆 Top Matching Profile: {top_candidate['name']} ({top_candidate['score']}%)")

            # Match Rankings Leaderboard display
            st.markdown("### 🏅 Evaluation Leaderboard")
            for position, data in enumerate(scoring_matrix, start=1):
                st.markdown(f"**#{position}** · {data['name']} · **{data['score']}%**")
                st.progress(int(float(data['score'])))

            st.markdown("<br>", unsafe_allow_html=True)

            # Deep Breakdown panels
            st.markdown("### 📋 Breakdown Matrix Analytics")
            for data in scoring_matrix:
                with st.expander(f"🔍 Analysis Overview: {data['name']} ({data['score']}%)"):
                    left_pane, right_pane = st.columns(2)
                    with left_pane:
                        st.markdown("#### <span style='color:#10B981'>Matched Structural Skills</span>", unsafe_allow_html=True)
                        if data["matched"]:
                            for skill in data["matched"]:
                                st.write(f"✔ {skill}")
                        else:
                            st.write("No major keywords tagged.")
                    with right_pane:
                        st.markdown("#### <span style='color:#EF4444'>Missing Requirements</span>", unsafe_allow_html=True)
                        if data["missing"]:
                            for skill in data["missing"]:
                                st.write(f"✖ {skill}")
                        else:
                            st.write("None")

        except Exception as err:
            st.error(f"Execution Error Encountered: {err}")