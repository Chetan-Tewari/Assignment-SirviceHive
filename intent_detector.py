"""
Intent Detection Module
Classifies user intent into: greeting, inquiry, or high-intent lead
"""
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
import os


IntentType = Literal["greeting", "inquiry", "high_intent"]


class IntentDetector:
    def __init__(self, llm_provider: str = "openai", model_name: str = "gpt-4o-mini"):
        """
        Initialize intent detector
        
        Args:
            llm_provider: "openai", "google", or "anthropic"
            model_name: Model name based on provider
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.llm = self._initialize_llm()
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an intent classification system for AutoStream, a video editing SaaS platform.

Classify the user's message into one of these three categories:

1. "greeting" - Casual greetings, small talk, or general conversation starters
   Examples: "Hi", "Hello", "How are you?", "What's up?"

2. "inquiry" - Questions about the product, pricing, features, or policies
   Examples: "Tell me about pricing", "What features do you offer?", "What's the refund policy?"

3. "high_intent" - User shows clear interest in signing up or purchasing
   Examples: "I want to sign up", "I'd like to try the Pro plan", "Can I get started?", "I'm ready to purchase"

Respond with ONLY the category name: "greeting", "inquiry", or "high_intent"
Do not include any explanation or additional text."""),
            ("human", "{user_message}")
        ])
    
    def _initialize_llm(self):
        """Initialize LLM based on provider"""
        if self.llm_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            return ChatOpenAI(model=self.model_name, temperature=0)
        
        elif self.llm_provider == "google":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable not set")
            
            # Try the specified model first, then newer alternatives
            models_to_try = [
                self.model_name,
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-flash-latest",
                "gemini-2.5-pro",
                "gemini-pro-latest",
                "gemini-1.5-flash",  # Fallback to older versions
                "gemini-1.5-pro",
                "gemini-pro",
            ]
            
            last_error = None
            for model in models_to_try:
                try:
                    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
                    # Skip test call - model will be tested on first use
                    return llm
                except Exception as e:
                    last_error = e
                    continue
            
            # If all specific models fail, try without model name (uses default)
            try:
                llm = ChatGoogleGenerativeAI(temperature=0)
                return llm
            except Exception as e:
                raise ValueError(f"Failed to initialize Google Gemini. Tried: {models_to_try}. Error: {last_error}")
        
        elif self.llm_provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
            return ChatAnthropic(model=self.model_name, temperature=0)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def detect_intent(self, user_message: str) -> IntentType:
        """Detect user intent from message"""
        chain = self.prompt_template | self.llm
        response = chain.invoke({"user_message": user_message})
        
        # Handle different response content formats
        content = response.content
        if isinstance(content, str):
            intent = content.strip().lower()
        elif isinstance(content, list):
            # Extract text from list format (Google Gemini)
            text_parts = [item.get('text', '') if isinstance(item, dict) else str(item) for item in content]
            intent = ' '.join(text_parts).strip().lower()
        elif isinstance(content, dict):
            intent = content.get('text', str(content)).strip().lower()
        else:
            intent = str(content).strip().lower()
        
        # Validate and normalize intent
        if intent in ["greeting", "inquiry", "high_intent"]:
            return intent
        elif "greeting" in intent:
            return "greeting"
        elif "inquiry" in intent or "question" in intent:
            return "inquiry"
        elif "high" in intent or "intent" in intent or "lead" in intent:
            return "high_intent"
        else:
            # Default to inquiry if unclear
            return "inquiry"
