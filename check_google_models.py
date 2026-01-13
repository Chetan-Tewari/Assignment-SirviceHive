"""
Script to check available Google Gemini models
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI

def list_available_models():
    """List available Google Gemini models"""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set")
        return
    
    print("Checking available models...")
    print("=" * 60)
    
    # Try different model names
    model_names = [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-pro",
        "models/gemini-1.5-flash",
        "models/gemini-1.5-pro",
        "models/gemini-pro",
    ]
    
    for model_name in model_names:
        try:
            print(f"\nTrying: {model_name}")
            llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
            response = llm.invoke("Hello")
            print(f"✅ SUCCESS! Model '{model_name}' works!")
            print(f"   Response: {response.content[:50]}...")
            return model_name
        except Exception as e:
            print(f"❌ Failed: {str(e)[:100]}")
    
    print("\n" + "=" * 60)
    print("None of the tested model names worked.")
    print("Please check your API key and ensure it has access to Gemini models.")

if __name__ == "__main__":
    list_available_models()
