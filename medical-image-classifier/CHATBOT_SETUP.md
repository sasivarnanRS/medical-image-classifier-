# AI Chatbot Setup Guide

The Medical Image Classifier now includes an AI-powered chatbot that can answer questions about the system, medical imaging, and predictions.

## Features

✅ **Intelligent Conversations**: Powered by Google Gemini AI  
✅ **Medical Context**: Understands medical imaging terminology  
✅ **Interactive UI**: Easy-to-use chat interface on the main page  
✅ **Real-time Responses**: Instant answers to your questions

## Installation

1. **Install the required package:**
   ```bash
   pip install google-generativeai
   ```

   Or install all requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. **Get a Google Gemini API Key:**
   - Visit: https://makersuite.google.com/app/apikey
   - Sign in with your Google account
   - Click "Create API Key"
   - Copy your API key

3. **Set the API Key as an environment variable:**
   
   On Windows (PowerShell):
   ```powershell
   $env:GEMINI_API_KEY="your-api-key-here"
   ```
   
   On Windows (CMD):
   ```cmd
   set GEMINI_API_KEY=your-api-key-here
   ```
   
   On Linux/Mac:
   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   ```

4. **Run the application:**
   ```bash
   python app.py
   ```

## Usage

1. Start the Flask application
2. Navigate to the main page (http://localhost:5000)
3. Scroll down to the AI Assistant section
4. Type your question and click Send (or press Enter)
5. Get instant AI-powered responses!

## Example Questions

- "What does Normal vs Abnormal mean?"
- "How does the classifier work?"
- "What types of medical images can I upload?"
- "Explain confidence scores"
- "What is Grad-CAM?"
- "How accurate is the model?"

## Features

### Questions About the System
- Classification methodology
- Model architecture
- Confidence scores
- Image preprocessing

### Medical Imaging Education
- Normal vs Abnormal findings
- Image types (X-ray, MRI, CT)
- Medical terminology
- Interpretation guidelines

### General Queries
- System capabilities
- Troubleshooting
- Best practices
- Feature explanations

## Troubleshooting

**Error: "Please set your GEMINI_API_KEY environment variable"**
- Make sure you've set the GEMINI_API_KEY environment variable
- Restart your terminal/IDE after setting the variable

**Error: "google-generativeai not installed"**
- Run: `pip install google-generativeai`

**API Errors:**
- Verify your API key is correct
- Check your internet connection
- Ensure you have API quota available

**Chatbot not responding:**
- Check browser console for errors
- Verify Flask app is running
- Check network tab for API calls

## Notes

- The chatbot uses Google's Gemini Pro model
- Responses are generated in real-time
- No chat history is stored
- All conversations are kept secure
- The chatbot has context about the medical imaging system

## Security

- API key should never be committed to version control
- Use environment variables for API keys
- For production, use secure secrets management

Enjoy your AI-powered medical imaging assistant! 🏥🤖

