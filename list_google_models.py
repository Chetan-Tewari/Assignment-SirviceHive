"""
Script to list available Google Gemini models
Note: This uses the LangChain integration to test models
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI

def list_models():
    """Test available Google Gemini models"""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set")
        print("Set it with: $env:GOOGLE_API_KEY='your-key'")
        return
    
    print("Testing Google Gemini Models:")
    print("=" * 60)
    
    # Common model names to test
    models_to_test = [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-pro",
        "gemini-1.5-flash-latest",
        "gemini-1.5-pro-latest",
    ]
    
    working_models = []
    
    for model_name in models_to_test:
        try:
            print(f"\nTesting: {model_name}...", end=" ")
            llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
            # Try a simple call
            response = llm.invoke("Hi")
            print(f"✅ WORKS!")
            working_models.append(model_name)
        except Exception as e:
            error_msg = str(e)
            if "404" in error_msg or "NOT_FOUND" in error_msg:
                print(f"❌ Not found")
            else:
                print(f"❌ Error: {error_msg[:50]}")
    
    print("\n" + "=" * 60)
    if working_models:
        print(f"\n✅ Working models: {', '.join(working_models)}")
        print(f"\nTo use a model, set:")
        print(f"  $env:GOOGLE_MODEL='{working_models[0]}'")
    else:
        print("\n❌ No working models found!")
        print("\nPossible solutions:")
        print("1. Check if your API key is valid")
        print("2. Ensure your API key has access to Gemini models")
        print("3. Try using OpenAI instead:")
        print("   $env:LLM_PROVIDER='openai'")
        print("   $env:OPENAI_API_KEY='your-openai-key'")

if __name__ == "__main__":
    list_models()
