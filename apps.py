import time
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_extras.add_vertical_space import add_vertical_space
from PyPDF2 import PdfReader
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
try:
    from langchain_community.vectorstores import FAISS
except ImportError:
    from langchain.vectorstores import FAISS

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.common.exceptions import NoSuchElementException
import warnings
import os
import json
warnings.filterwarnings('ignore')

# Load API key from environment or Streamlit secrets
def get_gemini_api_key():
    """Get Gemini API key from environment variables, Streamlit secrets, or session state"""
    if 'gemini_api_key' in st.session_state and st.session_state.gemini_api_key:
        return st.session_state.gemini_api_key
    
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (FileNotFoundError, KeyError):
        pass
    
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key
    
    return None


def streamlit_config():
    st.set_page_config(page_title='CVision', layout="wide")
    
    page_background_color = """
    <style>
    [data-testid="stHeader"] 
    {
    background: rgba(0,0,0,0);
    }
    </style>
    """
    st.markdown(page_background_color, unsafe_allow_html=True)
    st.markdown(f'<h1 style="text-align: center;">CVision</h1>',
                unsafe_allow_html=True)


class resume_analyzer:
    
    @staticmethod
    def pdf_to_chunks(pdf):
        """Extract text from PDF and split into chunks"""
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=200,
            length_function=len)
        chunks = text_splitter.split_text(text=text)
        return chunks

    @staticmethod
    def gemini_analyze(gemini_api_key, chunks, analyze_prompt):
        """
        Use Gemini with FAISS for vector similarity search and analysis
        """
        try:
            genai.configure(api_key=gemini_api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            
            # Create embeddings using HuggingFace
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
            
            # Get similar chunks
            docs = vectorstore.similarity_search(query=analyze_prompt, k=3)
            context = "\n".join([doc.page_content for doc in docs])
            
            # Use Gemini with structured prompt
            full_prompt = f"""Based on the following resume context:

{context}

{analyze_prompt}"""
            
            response = model.generate_content(full_prompt)
            return response.text
            
        except Exception as e:
            error_msg = str(e)
            if "API key" in error_msg or "authentication" in error_msg.lower():
                raise Exception(f"API Key Error: Please verify your Gemini API key is correct and valid.")
            elif "quota" in error_msg.lower():
                raise Exception(f"Quota Error: API quota exceeded. Please check your Gemini account.")
            elif "timeout" in error_msg.lower():
                raise Exception(f"Timeout Error: Request took too long. Please try again.")
            else:
                raise Exception(f"Processing Error: {error_msg}")

    @staticmethod
    def summary_prompt(chunks):
        """Generate structured summary prompt"""
        query = f'''Provide a detailed summarization of the resume in plain readable text format.

Include:
- Overall professional summary
- Key experiences and achievements
- Education background
- Technical skills (highlight with ✅ if strong)
- Soft skills
- Years of experience
- Career level (ENTRY/JUNIOR/MID/SENIOR/LEAD)
- Overall assessment

Format with:
- Clear section headers
- Bullet points with hyphens (-)
- ✅ prefix for positive/strong points
- ❌ prefix for weak or missing areas
- NO JSON, NO CURLY BRACES, NO BRACKETS

Resume chunk for analysis:
{chunks}'''
        return query

    @staticmethod
    def strength_prompt(summary):
        """Generate structured strength analysis prompt"""
        query = f'''Analyze the strengths of the provided resume in plain readable text format.

Include:
- Key strength areas with descriptions and ratings
- Main competitive advantages
- Overall strength score (0-100)
- Why these strengths matter

Format with:
- ✅ prefix for each strength point
- Clear section headers
- Bullet points with hyphens (-)
- Simple explanations
- NO JSON, NO CURLY BRACES, NO BRACKETS

Resume Data:
{summary}'''
        return query

    @staticmethod
    def weakness_prompt(summary):
        """Generate structured weakness analysis prompt"""
        query = f'''Analyze the weaknesses and improvement areas in plain readable text format.

Include:
- Weakness areas with descriptions and severity (HIGH/MEDIUM/LOW)
- Skill gaps and missing competencies
- Suggested actionable improvements
- Overall weakness score (0-100)

Format with:
- ❌ prefix for each weakness
- Clear section headers
- Bullet points with hyphens (-)
- Actionable recommendations
- NO JSON, NO CURLY BRACES, NO BRACKETS

Resume Data:
{summary}'''
        return query

    @staticmethod
    def job_description_match_prompt(job_description, resume_summary):
        """Generate job matching prompt"""
        query = f'''Compare the resume with the job description in plain readable text format.

Provide:
- Overall match score (0-100 percentage)
- Match level (EXCELLENT/GOOD/MODERATE/POOR)
- Matched skills between resume and job
- Missing skills required by the job
- Key strengths that align with the role
- Areas needing improvement
- Clear recommendation on fit

Format with:
- ✅ prefix for matched skills and aligned strengths
- ❌ prefix for missing skills and gaps
- Clear section headers
- Bullet points with hyphens (-)
- NO JSON, NO CURLY BRACES, NO BRACKETS

Job Description:
{job_description}

Resume Summary:
{resume_summary}'''
        return query

    @staticmethod
    def job_title_prompt(summary):
        """Generate job title suggestions prompt"""
        query = f'''Suggest suitable job roles based on the resume in plain readable text format.

Include:
- Suggested job roles with match scores (0-100) and reasoning
- Top 3 best matching roles
- Recommended industries
- Career growth path progression

Format with:
- ✅ prefix for each suggested role
- Match score as percentage (e.g., 85%)
- Clear reasoning for each match
- Bullet points with hyphens (-)
- NO JSON, NO CURLY BRACES, NO BRACKETS

Resume Summary:
{summary}'''
        return query

    @staticmethod
    def brutal_hiring_manager_review(summary):
        """Generate a brutally honest hiring manager review in plain text format"""
        query = f'''Brutally analyze this resume from the perspective of a hiring manager at a top Indian company. 

Tell me:
1. What's weak
2. What's vague
3. What will get me rejected in 10 seconds
4. What's completely missing

Don't sugarcoat anything. Be direct, harsh, and frank.

Format your response with:
- Use "❌" prefix for negative/weak points
- Use "✅" prefix for positive/actionable points
- Use "⚠️" prefix for warnings
- Clear section headers
- Simple bullet points with hyphens (-)
- NO JSON, NO CURLY BRACES, NO BRACKETS

Resume Data:
{summary}

CRITICAL: Return ONLY plain readable text. Do not use JSON format under any circumstances. Write in natural language with emojis as markers.'''
        return query

    @staticmethod
    def parse_json_response(response_text):
        """Parse JSON from response, handling markdown formatting"""
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            if "```json" in response_text:
                json_str = response_text.split("```json")[1].split("```")[0].strip()
                return json.loads(json_str)
            elif "```" in response_text:
                json_str = response_text.split("```")[1].split("```")[0].strip()
                return json.loads(json_str)
            return {"raw_response": response_text}

    @staticmethod
    def resume_summary():
        """Resume Summary Page"""
        with st.form(key='Summary'):
            add_vertical_space(1)
            pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
            add_vertical_space(2)
            submit = st.form_submit_button(label='Submit')
            add_vertical_space(1)
        
        add_vertical_space(3)
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if pdf is not None:
                try:
                    with st.spinner('Processing...'):
                        pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)
                        summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                        summary = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, summary_prompt)
                    
                    st.markdown(f'<h4 style="color: orange;">Summary:</h4>', unsafe_allow_html=True)
                    add_vertical_space(1)
                    resume_analyzer.display_formatted_response(summary)
                    
                except Exception as e:
                    st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
            elif pdf is None:
                st.markdown(f'<h5 style="text-align: center;color: orange;">Please Upload Your Resume</h5>', unsafe_allow_html=True)

    @staticmethod
    def resume_strength():
        """Resume Strength Analysis Page"""
        with st.form(key='Strength'):
            add_vertical_space(1)
            pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
            add_vertical_space(2)
            submit = st.form_submit_button(label='Submit')
            add_vertical_space(1)
        
        add_vertical_space(3)
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if pdf is not None:
                try:
                    with st.spinner('Processing...'):
                        pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)
                        summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                        summary = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, summary_prompt)
                        
                        strength_prompt = resume_analyzer.strength_prompt(summary)
                        strength = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, strength_prompt)
                    
                    st.markdown(f'<h4 style="color: orange;">Strength Analysis:</h4>', unsafe_allow_html=True)
                    add_vertical_space(1)
                    resume_analyzer.display_formatted_response(strength)
                    
                except Exception as e:
                    st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
            elif pdf is None:
                st.markdown(f'<h5 style="text-align: center;color: orange;">Please Upload Your Resume</h5>', unsafe_allow_html=True)

    @staticmethod
    def resume_weakness():
        """Resume Weakness Analysis Page"""
        with st.form(key='Weakness'):
            add_vertical_space(1)
            pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
            add_vertical_space(2)
            submit = st.form_submit_button(label='Submit')
            add_vertical_space(1)
        
        add_vertical_space(3)
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if pdf is not None:
                try:
                    with st.spinner('Processing...'):
                        pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)
                        summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                        summary = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, summary_prompt)
                        
                        weakness_prompt = resume_analyzer.weakness_prompt(summary)
                        weakness = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, weakness_prompt)
                    
                    st.markdown(f'<h4 style="color: orange;">Weakness & Improvement Areas:</h4>', unsafe_allow_html=True)
                    add_vertical_space(1)
                    resume_analyzer.display_formatted_response(weakness)
                    
                except Exception as e:
                    st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
            elif pdf is None:
                st.markdown(f'<h5 style="text-align: center;color: orange;">Please Upload Your Resume</h5>', unsafe_allow_html=True)

    @staticmethod
    def job_description_matcher():
        """Job Description Matcher Page"""
        with st.form(key='JobMatcher'):
            add_vertical_space(1)
            
            st.markdown('<h4 style="color: orange;">Step 1: Paste Job Description</h4>', unsafe_allow_html=True)
            job_description = st.text_area(
                label='Job Description',
                height=200,
                placeholder='Paste the complete job description here...'
            )
            
            add_vertical_space(2)
            
            st.markdown('<h4 style="color: orange;">Step 2: Upload Resumes</h4>', unsafe_allow_html=True)
            st.write("Upload one or more resumes to compare against the job description (Max 5)")
            
            resumes = st.file_uploader(
                label='Upload Resumes (PDF)',
                type='pdf',
                accept_multiple_files=True
            )
            
            add_vertical_space(2)
            submit = st.form_submit_button(label='Analyze Resumes')
            add_vertical_space(1)
        
        add_vertical_space(3)
        
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if not job_description.strip():
                st.error("❌ Please paste a job description")
                return
            
            if not resumes:
                st.error("❌ Please upload at least one resume")
                return
            
            if len(resumes) > 5:
                st.error("❌ Maximum 5 resumes allowed")
                return
            
            try:
                with st.spinner('Analyzing resumes against job description...'):
                    results = []
                    
                    for idx, resume_pdf in enumerate(resumes, 1):
                        with st.spinner(f'Processing resume {idx}/{len(resumes)}...'):
                            pdf_chunks = resume_analyzer.pdf_to_chunks(resume_pdf)
                            
                            # Get resume summary
                            summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                            resume_summary = resume_analyzer.gemini_analyze(
                                gemini_api_key,
                                pdf_chunks,
                                summary_prompt
                            )
                            
                            # Get job match analysis
                            match_prompt = resume_analyzer.job_description_match_prompt(
                                job_description,
                                resume_summary
                            )
                            match_analysis = resume_analyzer.gemini_analyze(
                                gemini_api_key,
                                pdf_chunks,
                                match_prompt
                            )
                            
                            # Extract match score from plain text response
                            score = 0
                            try:
                                import re
                                # Look for percentage pattern (e.g., "85%")
                                percent_match = re.search(r'(\d+)%', match_analysis)
                                if percent_match:
                                    score = int(percent_match.group(1))
                                # Also look for "score", "match", "percentage" patterns
                                elif re.search(r'score.*?(\d+)', match_analysis, re.IGNORECASE):
                                    score_match = re.search(r'score.*?(\d+)', match_analysis, re.IGNORECASE)
                                    score = int(score_match.group(1))
                            except:
                                score = 50  # Default to 50 if score extraction fails
                            
                            results.append({
                                'resume_name': resume_pdf.name,
                                'match_score': score,
                                'analysis': match_analysis,
                                'summary': resume_summary
                            })
                    
                    # Sort by match score
                    results.sort(key=lambda x: x['match_score'], reverse=True)
                    
                    # Display Results
                    st.markdown('<h3 style="color: orange;">📊 Analysis Results</h3>', unsafe_allow_html=True)
                    add_vertical_space(2)
                    
                    # Display ranking
                    st.markdown('<h4 style="color: lightgreen;">Resume Rankings:</h4>', unsafe_allow_html=True)
                    
                    for rank, result in enumerate(results, 1):
                        col1, col2, col3 = st.columns([0.3, 0.4, 0.3])
                        
                        with col1:
                            st.metric(label=f"Rank #{rank}", value=f"{result['match_score']}%")
                        
                        with col2:
                            st.write(f"**{result['resume_name']}**")
                        
                        with col3:
                            if result['match_score'] >= 75:
                                st.success("✅ Highly Suitable")
                            elif result['match_score'] >= 50:
                                st.warning("⚠️ Moderately Suitable")
                            else:
                                st.info("ℹ️ May Not Be Suitable")
                    
                    add_vertical_space(3)
                    
                    # Display detailed analysis
                    st.markdown('<h4 style="color: lightblue;">Detailed Analysis:</h4>', unsafe_allow_html=True)
                    
                    for idx, result in enumerate(results, 1):
                        with st.expander(label=f"📄 {idx}. {result['resume_name']} (Score: {result['match_score']}%)", expanded=(idx==1)):
                            st.markdown(f'<h5 style="color: orange;">Match Analysis:</h5>', unsafe_allow_html=True)
                            resume_analyzer.display_formatted_response(result['analysis'])
                            
                            with st.expander(label="Resume Summary"):
                                resume_analyzer.display_formatted_response(result['summary'])
                    
                    add_vertical_space(2)
                    st.success("✅ Analysis Complete!")
                    
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")

    @staticmethod
    def job_title_suggestion():
        """Job Title Suggestions Page"""
        with st.form(key='JobSuggestion'):
            add_vertical_space(1)
            pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
            add_vertical_space(2)
            submit = st.form_submit_button(label='Get Suggestions')
            add_vertical_space(1)
        
        add_vertical_space(3)
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if pdf is not None:
                try:
                    with st.spinner('Generating suggestions...'):
                        pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)
                        summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                        summary = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, summary_prompt)
                        
                        job_prompt = resume_analyzer.job_title_prompt(summary)
                        suggestions = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, job_prompt)
                    
                    st.markdown(f'<h4 style="color: orange;">Recommended Job Roles:</h4>', unsafe_allow_html=True)
                    add_vertical_space(1)
                    resume_analyzer.display_formatted_response(suggestions)
                    
                except Exception as e:
                    st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
            elif pdf is None:
                st.markdown(f'<h5 style="text-align: center;color: orange;">Please Upload Your Resume</h5>', unsafe_allow_html=True)

    @staticmethod
    def json_to_plain_text(data):
        """Convert JSON response to plain readable text"""
        if not isinstance(data, dict):
            return str(data)
        
        text_output = []
        
        # Process each field in the JSON
        if "10secondRejectReasons" in data and data["10secondRejectReasons"]:
            text_output.append("❌ 10 SECOND REJECT REASONS:")
            for reason in data["10secondRejectReasons"]:
                text_output.append(f"  - {reason}")
            text_output.append("")
        
        if "weakAreas" in data and data["weakAreas"]:
            text_output.append("❌ WEAK AREAS:")
            for item in data["weakAreas"]:
                if isinstance(item, dict):
                    area = item.get("area", "")
                    problem = item.get("problem", "")
                    impact = item.get("impact", "")
                    severity = item.get("severity", "")
                    text_output.append(f"  • {area} [{severity}]")
                    text_output.append(f"    Problem: {problem}")
                    text_output.append(f"    Impact: {impact}")
            text_output.append("")
        
        if "vagueClaimsToFix" in data and data["vagueClaimsToFix"]:
            text_output.append("❌ VAGUE CLAIMS TO FIX:")
            for item in data["vagueClaimsToFix"]:
                if isinstance(item, dict):
                    claim = item.get("claim", "")
                    why_vague = item.get("whyVague", "")
                    how_to_improve = item.get("howToImprove", "")
                    text_output.append(f"  • Claim: {claim}")
                    text_output.append(f"    Why it's vague: {why_vague}")
                    text_output.append(f"    How to improve: {how_to_improve}")
            text_output.append("")
        
        if "completelyMissing" in data and data["completelyMissing"]:
            text_output.append("❌ COMPLETELY MISSING:")
            for item in data["completelyMissing"]:
                text_output.append(f"  - {item}")
            text_output.append("")
        
        if "redFlags" in data and data["redFlags"]:
            text_output.append("⚠️ RED FLAGS:")
            for flag in data["redFlags"]:
                text_output.append(f"  - {flag}")
            text_output.append("")
        
        if "honestAssessment" in data and data["honestAssessment"]:
            text_output.append("📋 HONEST ASSESSMENT:")
            text_output.append(f"  {data['honestAssessment']}")
            text_output.append("")
        
        if "chanceOfGettingInterview" in data and data["chanceOfGettingInterview"]:
            chance = data["chanceOfGettingInterview"]
            text_output.append(f"📞 CHANCE OF GETTING INTERVIEW: {chance}")
            text_output.append("")
        
        if "howToNotGetRejectedInSeconds" in data and data["howToNotGetRejectedInSeconds"]:
            text_output.append("✅ HOW TO NOT GET REJECTED IN SECONDS:")
            for tip in data["howToNotGetRejectedInSeconds"]:
                text_output.append(f"  - {tip}")
            text_output.append("")
        
        if "whatNeedsToChange" in data and data["whatNeedsToChange"]:
            text_output.append("✅ WHAT NEEDS TO CHANGE:")
            for change in data["whatNeedsToChange"]:
                text_output.append(f"  - {change}")
            text_output.append("")
        
        if "finalVerdict" in data and data["finalVerdict"]:
            text_output.append("🎯 FINAL VERDICT:")
            text_output.append(f"  {data['finalVerdict']}")
        
        return "\n".join(text_output)

    @staticmethod
    def display_formatted_response(response_text):
        """Generic display function with color coding for any analysis response"""
        if not response_text:
            return
        
        # Try to parse as JSON first
        try:
            json_data = json.loads(response_text)
            # Convert JSON to readable format
            response_text = resume_analyzer.json_to_readable_format(json_data)
        except:
            # If not JSON, use as is
            pass
        
        # Split text into lines and apply color formatting
        lines = response_text.split('\n')
        
        for line in lines:
            if not line.strip():
                st.markdown("")
                continue
            
            # Red for negative indicators
            if any(indicator in line.upper() for indicator in ['❌', 'WEAK', 'REJECT', 'MISSING', 'VAGUE', 'FLAG', 'PROBLEM', 'GAP', 'IMPROVEMENT']):
                st.markdown(f'<p style="color: red;">{line}</p>', unsafe_allow_html=True)
            # Green for positive indicators
            elif any(indicator in line.upper() for indicator in ['✅', 'STRENGTH', 'MATCH', 'EXCELLENT', 'GOOD', 'STRONG', 'ADVANTAGE', 'SKILL:']):
                st.markdown(f'<p style="color: green;">{line}</p>', unsafe_allow_html=True)
            # Orange for headers and important info
            elif ':' in line or any(indicator in line for indicator in ['⚠️', '📋', '📞', '🎯', '📊']):
                st.markdown(f'<p style="color: orange;"><b>{line}</b></p>', unsafe_allow_html=True)
            else:
                st.markdown(f'<p>{line}</p>', unsafe_allow_html=True)

    @staticmethod
    def json_to_readable_format(data):
        """Convert any JSON response to readable plain text format"""
        if not isinstance(data, dict):
            return str(data)
        
        text_output = []
        
        # Handle different types of analysis responses
        # For summary responses
        if "summary" in data:
            text_output.append("📋 SUMMARY:")
            text_output.append(f"  {data['summary']}")
            text_output.append("")
        
        # For key experiences
        if "keyExperience" in data and data["keyExperience"]:
            text_output.append("✅ KEY EXPERIENCE:")
            for exp in data["keyExperience"]:
                text_output.append(f"  - {exp}")
            text_output.append("")
        
        # For education
        if "educationBackground" in data and data["educationBackground"]:
            text_output.append("🎓 EDUCATION:")
            text_output.append(f"  {data['educationBackground']}")
            text_output.append("")
        
        # For technical skills
        if "technicalSkills" in data and data["technicalSkills"]:
            text_output.append("💻 TECHNICAL SKILLS:")
            skills_text = ", ".join(data["technicalSkills"])
            text_output.append(f"  {skills_text}")
            text_output.append("")
        
        # For soft skills
        if "softSkills" in data and data["softSkills"]:
            text_output.append("🤝 SOFT SKILLS:")
            skills_text = ", ".join(data["softSkills"])
            text_output.append(f"  {skills_text}")
            text_output.append("")
        
        # For years of experience
        if "yearsOfExperience" in data and data["yearsOfExperience"]:
            text_output.append(f"📈 YEARS OF EXPERIENCE: {data['yearsOfExperience']}")
            text_output.append("")
        
        # For current level
        if "currentLevel" in data and data["currentLevel"]:
            text_output.append(f"🎯 CURRENT LEVEL: {data['currentLevel']}")
            text_output.append("")
        
        # For strengths
        if "strengths" in data and data["strengths"]:
            text_output.append("✅ STRENGTHS:")
            for item in data["strengths"]:
                if isinstance(item, dict):
                    area = item.get("area", "")
                    description = item.get("description", "")
                    rating = item.get("rating", "")
                    text_output.append(f"  • {area} - {description} (Rating: {rating})")
                else:
                    text_output.append(f"  - {item}")
            text_output.append("")
        
        if "keyStrengths" in data and data["keyStrengths"]:
            text_output.append("✅ KEY STRENGTHS:")
            for strength in data["keyStrengths"]:
                text_output.append(f"  - {strength}")
            text_output.append("")
        
        if "competitiveAdvantages" in data and data["competitiveAdvantages"]:
            text_output.append("✅ COMPETITIVE ADVANTAGES:")
            for advantage in data["competitiveAdvantages"]:
                text_output.append(f"  - {advantage}")
            text_output.append("")
        
        # For weaknesses
        if "weaknesses" in data and data["weaknesses"]:
            text_output.append("❌ WEAKNESSES:")
            for item in data["weaknesses"]:
                if isinstance(item, dict):
                    area = item.get("area", "")
                    description = item.get("description", "")
                    severity = item.get("severity", "")
                    text_output.append(f"  • {area} [{severity}] - {description}")
                else:
                    text_output.append(f"  - {item}")
            text_output.append("")
        
        if "improvementAreas" in data and data["improvementAreas"]:
            text_output.append("⚠️ IMPROVEMENT AREAS:")
            for area in data["improvementAreas"]:
                text_output.append(f"  - {area}")
            text_output.append("")
        
        if "skillGaps" in data and data["skillGaps"]:
            text_output.append("❌ SKILL GAPS:")
            for gap in data["skillGaps"]:
                text_output.append(f"  - {gap}")
            text_output.append("")
        
        if "suggestedActions" in data and data["suggestedActions"]:
            text_output.append("✅ SUGGESTED ACTIONS:")
            for action in data["suggestedActions"]:
                text_output.append(f"  - {action}")
            text_output.append("")
        
        # For job matching
        if "matchScore" in data:
            match_score = data.get("matchScore", 0)
            match_level = data.get("matchLevel", "")
            text_output.append(f"📊 MATCH SCORE: {match_score}% ({match_level})")
            text_output.append("")
        
        if "matchedSkills" in data and data["matchedSkills"]:
            text_output.append("✅ MATCHED SKILLS:")
            for skill in data["matchedSkills"]:
                text_output.append(f"  - {skill}")
            text_output.append("")
        
        if "missingSkills" in data and data["missingSkills"]:
            text_output.append("❌ MISSING SKILLS:")
            for skill in data["missingSkills"]:
                text_output.append(f"  - {skill}")
            text_output.append("")
        
        if "recommendation" in data and data["recommendation"]:
            text_output.append(f"💡 RECOMMENDATION: {data['recommendation']}")
            text_output.append("")
        
        # For job suggestions
        if "suggestedRoles" in data and data["suggestedRoles"]:
            text_output.append("🎯 SUGGESTED ROLES:")
            for item in data["suggestedRoles"]:
                if isinstance(item, dict):
                    role = item.get("role", "")
                    score = item.get("matchScore", "")
                    reasoning = item.get("reasoning", "")
                    text_output.append(f"  • {role} (Match: {score}%)")
                    text_output.append(f"    Reasoning: {reasoning}")
                else:
                    text_output.append(f"  - {item}")
            text_output.append("")
        
        if "topThreeRoles" in data and data["topThreeRoles"]:
            text_output.append("🏆 TOP THREE ROLES:")
            for role in data["topThreeRoles"]:
                text_output.append(f"  - {role}")
            text_output.append("")
        
        if "industryRecommendations" in data and data["industryRecommendations"]:
            text_output.append("🏢 INDUSTRY RECOMMENDATIONS:")
            for industry in data["industryRecommendations"]:
                text_output.append(f"  - {industry}")
            text_output.append("")
        
        if "careerGrowthPath" in data and data["careerGrowthPath"]:
            text_output.append("📈 CAREER GROWTH PATH:")
            for level in data["careerGrowthPath"]:
                text_output.append(f"  → {level}")
            text_output.append("")
        
        # For overall assessment
        if "overallAssessment" in data and data["overallAssessment"]:
            text_output.append("📋 OVERALL ASSESSMENT:")
            text_output.append(f"  {data['overallAssessment']}")
            text_output.append("")
        
        if "overallStrengthScore" in data:
            text_output.append(f"✅ OVERALL STRENGTH SCORE: {data['overallStrengthScore']}/100")
            text_output.append("")
        
        if "overallWeaknessScore" in data:
            text_output.append(f"❌ OVERALL WEAKNESS SCORE: {data['overallWeaknessScore']}/100")
            text_output.append("")
        
        # Brutal review fields
        if "10secondRejectReasons" in data and data["10secondRejectReasons"]:
            text_output.append("❌ 10 SECOND REJECT REASONS:")
            for reason in data["10secondRejectReasons"]:
                text_output.append(f"  - {reason}")
            text_output.append("")
        
        if "honestAssessment" in data and data["honestAssessment"]:
            text_output.append("📋 HONEST ASSESSMENT:")
            text_output.append(f"  {data['honestAssessment']}")
            text_output.append("")
        
        if "chanceOfGettingInterview" in data and data["chanceOfGettingInterview"]:
            text_output.append(f"📞 CHANCE OF GETTING INTERVIEW: {data['chanceOfGettingInterview']}")
            text_output.append("")
        
        if "finalVerdict" in data and data["finalVerdict"]:
            text_output.append(f"🎯 FINAL VERDICT: {data['finalVerdict']}")
            text_output.append("")
        
        return "\n".join(text_output) if text_output else str(data)

    @staticmethod
    def brutal_hiring_review():
        """Brutal Hiring Manager Review Page"""
        with st.form(key='BrutalReview'):
            add_vertical_space(1)
            pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
            add_vertical_space(2)
            submit = st.form_submit_button(label='Get Brutal Review')
            add_vertical_space(1)
        
        add_vertical_space(3)
        if submit:
            gemini_api_key = get_gemini_api_key()
            if not gemini_api_key:
                st.error("❌ Please set GEMINI_API_KEY environment variable")
                return
                
            if pdf is not None:
                try:
                    with st.spinner('Analyzing your resume...'):
                        pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)
                        summary_prompt = resume_analyzer.summary_prompt(pdf_chunks)
                        summary = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, summary_prompt)
                        
                        brutal_prompt = resume_analyzer.brutal_hiring_manager_review(summary)
                        brutal_review = resume_analyzer.gemini_analyze(gemini_api_key, pdf_chunks, brutal_prompt)
                    
                    st.markdown(f'<h4 style="color: orange;">🔥 Brutal Hiring Manager Review:</h4>', unsafe_allow_html=True)
                    add_vertical_space(1)
                    resume_analyzer.display_formatted_response(brutal_review)
                    
                except Exception as e:
                    st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
            elif pdf is None:
                st.markdown(f'<h5 style="text-align: center;color: orange;">Please Upload Your Resume</h5>', unsafe_allow_html=True)


# Main Application
def main():
    streamlit_config()
    
    with st.sidebar:
        st.markdown("---")
        st.markdown(f'<h3 style="color: orange;">Settings</h3>', unsafe_allow_html=True)
        
        # Option menu
        selected = option_menu(
            menu_title="Menu",
            options=["Resume Summary", "Strengths", "Weaknesses", "Brutal Review", "Job Matcher", "Job Suggestions"],
            icons=['file-text', 'star', 'exclamation', 'fire', 'briefcase', 'target'],
            menu_icon="cast",
            default_index=0,
        )
        

    
    # Route to selected page
    if selected == "Resume Summary":
        resume_analyzer.resume_summary()
    elif selected == "Strengths":
        resume_analyzer.resume_strength()
    elif selected == "Weaknesses":
        resume_analyzer.resume_weakness()
    elif selected == "Brutal Review":
        resume_analyzer.brutal_hiring_review()
    elif selected == "Job Matcher":
        resume_analyzer.job_description_matcher()
    elif selected == "Job Suggestions":
        resume_analyzer.job_title_suggestion()


if __name__ == "__main__":
    main()
