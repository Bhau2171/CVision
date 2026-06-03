# Gemini AI Integration Guide

## Overview

This guide shows how to use the new Gemini-based AI utilities for resume analysis, job matching, and comparing multiple resumes with FAISS vector similarity.

## Key Features

- **Gemini 2.5 Flash Model**: Latest fast and efficient inference
- **Structured JSON Responses**: All responses follow predefined JSON schemas
- **FAISS Vector Search**: Efficient similarity search for relevant context
- **HuggingFace Embeddings**: Free, lightweight embeddings (no API calls)
- **Job Matching**: Compare resumes against job descriptions
- **Resume Comparison**: Analyze multiple resumes for the same position

## Installation

1. Update dependencies:

```bash
pip install -r requirements.txt
```

2. Set up your Gemini API key (see API_KEY_SETUP.md)

## Usage Examples

### 1. Basic Resume Analysis

```python
from gemini_utils import GeminiAnalyzer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

# Initialize analyzer
analyzer = GeminiAnalyzer()

# Extract text from PDF
pdf_reader = PdfReader("resume.pdf")
text = "".join(page.extract_text() for page in pdf_reader.pages)

# Split into chunks for FAISS
text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=200)
chunks = text_splitter.split_text(text)

# Get resume summary with structured JSON
summary = analyzer.resume_analysis(chunks, analysis_type="summary")
print(summary)
```

### 2. Resume Strength & Weakness Analysis

```python
# Strength analysis
strength = analyzer.resume_analysis(chunks, analysis_type="strength")
print("Strengths:", strength)

# Weakness analysis
weakness = analyzer.resume_analysis(chunks, analysis_type="weakness")
print("Weaknesses:", weakness)

# Job suggestions
suggestions = analyzer.resume_analysis(chunks, analysis_type="job_suggestion")
print("Suggested Roles:", suggestions)
```

### 3. Job Matching - Single Resume

```python
job_description = """
Senior Python Developer
Requirements:
- 5+ years Python development
- Experience with FastAPI/Django
- PostgreSQL and Redis
- AWS/GCP cloud platform
- Team leadership experience
- Salary: $120-150K
"""

# Match resume against job
match_result = analyzer.job_matching(chunks, job_description)
print("Match Analysis:", match_result)

# Detailed analysis specific to job
detailed = analyzer.resume_vs_job_detailed(chunks, job_description)
print("Detailed Analysis:", detailed)
```

### 4. Compare Multiple Resumes

```python
# Prepare resumes dictionary
resumes = {
    "Candidate A": "text from resume A",
    "Candidate B": "text from resume B",
    "Candidate C": "text from resume C"
}

job_description = "Senior ML Engineer with 5+ years experience..."

# Compare all resumes against job
results = analyzer.compare_multiple_resumes(resumes, job_description)

# Print results for each candidate
for candidate, analysis in results.items():
    print(f"\n{candidate}:")
    print(analysis)
```

### 5. Parse JSON Responses

```python
# Responses may come with markdown formatting, use parser:
parsed = analyzer.parse_json_response(match_result)
print(parsed["matchScore"])
print(parsed["matchedSkills"])
print(parsed["recommendation"])
```

## JSON Response Schemas

### Resume Summary

```json
{
  "summary": "string",
  "keyExperience": ["exp1", "exp2"],
  "educationBackground": "string",
  "technicalSkills": ["skill1", "skill2"],
  "softSkills": ["skill1", "skill2"],
  "yearsOfExperience": "number",
  "currentLevel": "ENTRY|JUNIOR|MID|SENIOR|LEAD",
  "overallAssessment": "string"
}
```

### Job Matching

```json
{
  "matchScore": "number 0-100",
  "matchLevel": "EXCELLENT|GOOD|MODERATE|POOR",
  "matchedSkills": ["skill1", "skill2"],
  "missingSkills": ["skill1"],
  "experienceAlignment": {
    "required": "string",
    "candidate": "string",
    "gap": "string"
  },
  "strengths": ["strength1"],
  "improvementAreas": ["area1"],
  "recommendation": "string"
}
```

### Resume vs Job (Detailed)

```json
{
  "jobRequirements": ["req1", "req2"],
  "strengthsForJob": [{ "strength": "string", "relevance": "HIGH|MEDIUM|LOW" }],
  "weaknessesForJob": [
    { "weakness": "string", "impact": "HIGH|MEDIUM|LOW", "solution": "string" }
  ],
  "skillAlignment": {
    "matched": ["skill1"],
    "missing": ["skill1"],
    "nice_to_have": ["skill1"]
  },
  "overallFitScore": "number 0-100",
  "actionItems": ["action1", "action2"]
}
```

## Advanced Features

### FAISS Context Extraction

The analyzer automatically extracts relevant resume sections using FAISS vector similarity:

```python
# Get top 3 most relevant chunks for a query
context = analyzer._get_faiss_context(chunks, "Python development skills", k=3)
```

### Custom Prompts

For custom analysis needs, use the base method:

```python
custom_prompt = """Analyze this resume for specific qualities..."""
result = analyzer.generate_with_structure(custom_prompt)
```

## Performance Notes

- **Fast**: Gemini 2.5 Flash is optimized for speed
- **Cost-effective**: Free embeddings with HuggingFace
- **Efficient**: FAISS reduces context needed for accurate analysis
- **Scalable**: Can process multiple resumes in parallel

## Troubleshooting

### API Key Issues

- Verify key in API_KEY_SETUP.md
- Check environment variable: `echo $env:GEMINI_API_KEY`

### JSON Parsing Errors

- Use `parse_json_response()` method which handles markdown formatting
- Ensure Gemini model is updated to gemini-2.5-flash

### Embedding Model Issues

- Model auto-downloads on first use (all-MiniLM-L6-v2)
- Ensure internet connection for initial download

## Integration with Streamlit

```python
import streamlit as st
from gemini_utils import GeminiAnalyzer

st.title("Resume Analyzer")

# Initialize in session state
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = GeminiAnalyzer()

# Upload resume
uploaded_file = st.file_uploader("Upload Resume")
if uploaded_file:
    # Process and analyze
    analysis = st.session_state.analyzer.resume_analysis(chunks)
    st.write(analysis)
```

## Next Steps

1. Update `app.py` to use `GeminiAnalyzer` instead of OpenAI functions
2. Add job description input for matching functionality
3. Create UI for multi-resume comparison
4. Add visualization for match scores and skill gaps
