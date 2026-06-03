"""
Gemini-based AI utilities for resume analysis and job matching
Using structured JSON prompts similar to industry patterns
"""

import google.generativeai as genai
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain.embeddings import HuggingFaceEmbeddings
try:
    from langchain_community.vectorstores import FAISS
except ImportError:
    from langchain.vectorstores import FAISS
import json
import os


class GeminiAnalyzer:
    def __init__(self, api_key=None):
        """Initialize Gemini with API key"""
        if api_key is None:
            api_key = os.getenv('GEMINI_API_KEY')
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.0-flash")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    def _get_faiss_context(self, chunks, query, k=3):
        """Extract relevant context using FAISS"""
        vectorstore = FAISS.from_texts(chunks, embedding=self.embeddings)
        docs = vectorstore.similarity_search(query=query, k=k)
        return "\n".join([doc.page_content for doc in docs])
    
    def generate_with_structure(self, prompt):
        """Generate content with Gemini"""
        response = self.model.generate_content(prompt)
        return response.text
    
    def resume_analysis(self, chunks, analysis_type="summary"):
        """
        Analyze resume with structured JSON output
        Types: summary, strength, weakness, job_suggestion
        """
        
        prompts = {
            "summary": {
                "name": "Resume Summary",
                "prompt": """Analyze the resume provided and create a comprehensive summary in ONLY the following JSON format without any additional notes:
{
    "summary": "string",
    "keyExperience": ["exp1", "exp2", "exp3"],
    "educationBackground": "string",
    "technicalSkills": ["skill1", "skill2", "skill3"],
    "softSkills": ["skill1", "skill2"],
    "yearsOfExperience": "number",
    "currentLevel": "ENTRY" | "JUNIOR" | "MID" | "SENIOR" | "LEAD",
    "overallAssessment": "string"
}
IMPORTANT: Return ONLY valid JSON without any additional text or markdown formatting."""
            },
            "strength": {
                "name": "Resume Strength Analysis",
                "prompt": """Analyze the strengths present in this resume in ONLY the following JSON format:
{
    "strengths": [
        {"area": "string", "description": "string", "rating": "number 1-5"}
    ],
    "keyStrengths": ["strength1", "strength2", "strength3"],
    "competitiveAdvantages": ["advantage1", "advantage2"],
    "marketability": "HIGH" | "MEDIUM" | "LOW",
    "uniqueSellingPoints": ["point1", "point2"],
    "overallStrengthScore": "number 0-100"
}
IMPORTANT: Return ONLY valid JSON without any additional text."""
            },
            "weakness": {
                "name": "Resume Weakness Analysis",
                "prompt": """Analyze weaknesses and improvements needed in this resume in ONLY the following JSON format:
{
    "weaknesses": [
        {"area": "string", "description": "string", "severity": "HIGH" | "MEDIUM" | "LOW"}
    ],
    "improvementAreas": ["area1", "area2", "area3"],
    "skillGaps": ["gap1", "gap2"],
    "careerGaps": "string",
    "suggestedActions": ["action1", "action2", "action3"],
    "overallWeaknessScore": "number 0-100"
}
IMPORTANT: Return ONLY valid JSON without any additional text."""
            },
            "job_suggestion": {
                "name": "Job Role Suggestions",
                "prompt": """Based on the resume provided, suggest suitable job roles in ONLY the following JSON format:
{
    "suggestedRoles": [
        {"role": "string", "matchScore": "number 0-100", "reasoning": "string"}
    ],
    "topThreeRoles": ["role1", "role2", "role3"],
    "industryRecommendations": ["industry1", "industry2"],
    "careerGrowthPath": ["level1", "level2", "level3"],
    "salaryRange": "string",
    "demandLevel": "HIGH" | "MEDIUM" | "LOW"
}
IMPORTANT: Return ONLY valid JSON without any additional text."""
            }
        }
        
        if analysis_type not in prompts:
            raise ValueError(f"Invalid analysis type. Choose from: {list(prompts.keys())}")
        
        prompt_config = prompts[analysis_type]
        context = self._get_faiss_context(chunks, prompt_config["prompt"], k=3)
        
        full_prompt = f"""Based on the following resume context:

{context}

{prompt_config["prompt"]}"""
        
        return self.generate_with_structure(full_prompt)
    
    def job_matching(self, resume_chunks, job_description):
        """
        Match resume against job description with detailed analysis
        """
        prompt = f"""You are an expert recruiter. Compare the provided resume with the job description and provide analysis in ONLY the following JSON format:
{{
    "matchScore": "number 0-100",
    "matchLevel": "EXCELLENT" | "GOOD" | "MODERATE" | "POOR",
    "matchedSkills": ["skill1", "skill2", "skill3"],
    "missingSkills": ["skill1", "skill2"],
    "experienceAlignment": {{"required": "string", "candidate": "string", "gap": "string"}},
    "salaryAlignment": "string",
    "strengths": ["strength1", "strength2"],
    "improvementAreas": ["improvement1", "improvement2"],
    "recommendation": "string",
    "quickAssessment": "string"
}}

Job Description:
{job_description}

IMPORTANT: Return ONLY valid JSON without any additional text."""
        
        context = self._get_faiss_context(resume_chunks, job_description, k=3)
        full_prompt = f"""Resume Context:
{context}

{prompt}"""
        
        return self.generate_with_structure(full_prompt)
    
    def resume_vs_job_detailed(self, resume_chunks, job_description):
        """
        Detailed strength and weakness analysis specific to job requirements
        """
        prompt = f"""Analyze the candidate resume against specific job requirements in ONLY the following JSON format:
{{
    "jobRequirements": ["req1", "req2", "req3"],
    "strengthsForJob": [
        {{"strength": "string", "relevance": "HIGH" | "MEDIUM" | "LOW"}}
    ],
    "weaknessesForJob": [
        {{"weakness": "string", "impact": "HIGH" | "MEDIUM" | "LOW", "solution": "string"}}
    ],
    "skillAlignment": {{"matched": ["skill1", "skill2"], "missing": ["skill1"], "nice_to_have": ["skill1"]}},
    "experienceRelevance": "string",
    "potentialForRole": "HIGH" | "MEDIUM" | "LOW",
    "trainingNeeded": ["training1", "training2"],
    "overallFitScore": "number 0-100",
    "actionItems": ["action1", "action2"]
}}

Job Description:
{job_description}

IMPORTANT: Return ONLY valid JSON without any additional text."""
        
        context = self._get_faiss_context(resume_chunks, job_description, k=3)
        full_prompt = f"""Resume Context:
{context}

{prompt}"""
        
        return self.generate_with_structure(full_prompt)
    
    def compare_multiple_resumes(self, resumes_dict, job_description):
        """
        Compare multiple resumes against a job description
        resumes_dict: {"candidate_name": "resume_text"}
        Returns: {"candidate_name": analysis_result}
        """
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=200)
        comparison_results = {}
        
        for candidate_name, resume_text in resumes_dict.items():
            chunks = text_splitter.split_text(resume_text)
            analysis = self.job_matching(chunks, job_description)
            comparison_results[candidate_name] = analysis
        
        return comparison_results
    
    def parse_json_response(self, response_text):
        """
        Parse JSON from response, handling potential markdown formatting
        """
        try:
            # Try direct parsing first
            return json.loads(response_text)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            if "```json" in response_text:
                json_str = response_text.split("```json")[1].split("```")[0].strip()
                return json.loads(json_str)
            elif "```" in response_text:
                json_str = response_text.split("```")[1].split("```")[0].strip()
                return json.loads(json_str)
            else:
                raise ValueError("Could not parse JSON from response")


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = GeminiAnalyzer(api_key="your-api-key")
    
    # Example: Analyze resume
    # resume_text = "..."
    # chunks = text_splitter.split_text(resume_text)
    # summary = analyzer.resume_analysis(chunks, "summary")
    # print(summary)
