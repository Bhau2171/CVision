# Environment Setup Guide

## How to Set Gemini API Key

The API key has been moved to the **backend** so it won't be asked from users on the frontend. You can set it in two ways:

### Option 1: Using Streamlit Secrets (Recommended for Development)

1. Edit or create the file: `.streamlit/secrets.toml`
2. Add your Gemini API key:
   ```
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
3. Save the file and restart the Streamlit app

### Option 2: Using Environment Variable (Recommended for Production)

Run this command in PowerShell before starting the app:

```powershell
$env:GEMINI_API_KEY = "your-gemini-api-key-here"
```

Or set it permanently in Windows:

1. Open Environment Variables (search for "Environment Variables" in Windows)
2. Click "New" under System variables
3. Variable name: `GEMINI_API_KEY`
4. Variable value: `your-actual-gemini-api-key`
5. Click OK and restart PowerShell

## Getting Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/apikey)
2. Click "Get API Key" → "Create API Key in new project"
3. Copy the generated API key
4. Use it in the setup above

## Verification

After setting the API key, run:

```powershell
cd 'c:\Users\Bhaumik Surve\Downloads\CVision'
python -m streamlit run app.py
```

The app will use Gemini 2.5 Flash model for all AI analysis!
