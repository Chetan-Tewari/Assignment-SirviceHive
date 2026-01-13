"""
Main Application for AutoStream Conversational AI Agent
"""
import os
import sys
from agent import AutoStreamAgent
from rag_pipeline import RAGPipeline


def print_banner():
    """Print welcome banner"""
    print("=" * 60)
    print("AutoStream Conversational AI Agent")
    print("=" * 60)
    print()


def print_help():
    """Print help message"""
    print("\nCommands:")
    print("  - Type your message to chat with the agent")
    print("  - Type 'quit' or 'exit' to end the conversation")
    print("  - Type 'help' to see this message")
    print("  - Type 'reset' to start a new conversation")
    print()


def main():
    """Main application loop"""
    print_banner()
    
    # Check for API keys
    llm_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    
    if llm_provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            print("ERROR: OPENAI_API_KEY environment variable not set")
            print("Please set it using: export OPENAI_API_KEY='your-key'")
            sys.exit(1)
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    elif llm_provider == "google":
        if not os.getenv("GOOGLE_API_KEY"):
            print("ERROR: GOOGLE_API_KEY environment variable not set")
            print("Please set it using: $env:GOOGLE_API_KEY='your-key'")
            print("\nIf you're having issues with Google Gemini, consider using OpenAI instead:")
            print("  $env:LLM_PROVIDER='openai'")
            print("  $env:OPENAI_API_KEY='your-openai-key'")
            sys.exit(1)
        # Use a newer model name that's available
        # Check if GOOGLE_MODEL is set to an old model name and suggest update
        env_model = os.getenv("GOOGLE_MODEL")
        if env_model in ["gemini-pro", "gemini-1.5-flash", "gemini-1.5-pro"]:
            print(f"⚠️  WARNING: GOOGLE_MODEL is set to '{env_model}' which may not be available.")
            print(f"   Consider updating to a newer model like 'gemini-2.5-flash'")
            print(f"   Set it with: $env:GOOGLE_MODEL='gemini-2.5-flash'")
            print()
        
        model_name = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")  # Updated to newer model
        print(f"Using model: {model_name}")
        print(f"Note: Run 'python list_google_models.py' to see all available models")
    elif llm_provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            print("ERROR: ANTHROPIC_API_KEY environment variable not set")
            print("Please set it using: export ANTHROPIC_API_KEY='your-key'")
            sys.exit(1)
        model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
    else:
        print(f"ERROR: Unsupported LLM provider: {llm_provider}")
        print("Supported providers: openai, google, anthropic")
        sys.exit(1)
    
    print(f"Using LLM Provider: {llm_provider}")
    print(f"Using Model: {model_name}")
    print()
    
    # Initialize agent
    try:
        print("Initializing agent...")
        rag_pipeline = RAGPipeline()
        agent = AutoStreamAgent(
            llm_provider=llm_provider,
            model_name=model_name,
            rag_pipeline=rag_pipeline
        )
        print("Agent initialized successfully!")
        print()
    except Exception as e:
        print(f"ERROR: Failed to initialize agent: {e}")
        sys.exit(1)
    
    # Conversation state
    state = None
    
    print("Agent is ready! Start chatting (type 'help' for commands)")
    print("-" * 60)
    
    # Main conversation loop
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ["quit", "exit"]:
                print("\nGoodbye! Thanks for chatting with AutoStream.")
                break
            
            if user_input.lower() == "help":
                print_help()
                continue
            
            if user_input.lower() == "reset":
                state = None
                print("\nConversation reset. Starting fresh!")
                continue
            
            # Process message
            response, state = agent.chat(user_input, state)
            
            # Display response
            print(f"\nAgent: {response}")
            
            # Show lead info if being collected
            if state.get("lead_info"):
                lead_info = state["lead_info"]
                if lead_info:
                    print(f"\n[Lead Info Collected: {lead_info}]")
            
            # Show intent
            intent = state.get("intent", "")
            if intent:
                print(f"[Intent: {intent}]")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! Thanks for chatting with AutoStream.")
            break
        except Exception as e:
            print(f"\nERROR: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
