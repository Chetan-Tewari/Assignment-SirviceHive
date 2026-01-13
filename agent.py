"""
LangGraph Agent with State Management
"""
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os
import operator

from rag_pipeline import RAGPipeline
from intent_detector import IntentDetector, IntentType
from tools import mock_lead_capture


class AgentState(TypedDict):
    """State schema for the agent"""
    messages: Annotated[list, operator.add]
    intent: str
    lead_info: dict
    conversation_turn: int


class AutoStreamAgent:
    def __init__(
        self,
        llm_provider: str = "openai",
        model_name: str = "gpt-4o-mini",
        rag_pipeline: RAGPipeline = None
    ):
        """
        Initialize AutoStream Agent
        
        Args:
            llm_provider: "openai", "google", or "anthropic"
            model_name: Model name based on provider
            rag_pipeline: RAG pipeline instance
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.llm = self._initialize_llm()
        self.rag_pipeline = rag_pipeline or RAGPipeline()
        self.intent_detector = IntentDetector(llm_provider, model_name)
        
        # Create tools
        from langchain_core.tools import StructuredTool
        
        self.tools = [
            StructuredTool.from_function(
                func=mock_lead_capture,
                name="mock_lead_capture",
                description="Captures a lead with name, email, and platform. Only call when all three pieces of information have been collected from the user."
            )
        ]
        self.tool_node = ToolNode(self.tools)
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        
        # Build graph
        self.graph = self._build_graph()
        self.app = self.graph.compile()
    
    def _initialize_llm(self):
        """Initialize LLM based on provider"""
        if self.llm_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            return ChatOpenAI(model=self.model_name, temperature=0.7)
        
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
                    llm = ChatGoogleGenerativeAI(model=model, temperature=0.7)
                    # Skip test call during initialization - model will be tested on first use
                    # This avoids hanging on slow network connections
                    print(f"✅ Initialized Google Gemini model: {model}")
                    return llm
                except Exception as e:
                    last_error = e
                    continue
            
            # If all specific models fail, try without model name (uses default)
            try:
                llm = ChatGoogleGenerativeAI(temperature=0.7)
                print(f"✅ Initialized Google Gemini with default model")
                return llm
            except Exception as e:
                error_msg = (
                    f"Failed to initialize Google Gemini. Tried models: {models_to_try}\n"
                    f"Error: {last_error}\n\n"
                    f"SOLUTIONS:\n"
                    f"1. Run 'python list_google_models.py' to see available models\n"
                    f"2. Set GOOGLE_MODEL to a working model name\n"
                    f"3. Switch to OpenAI: Set LLM_PROVIDER='openai' and OPENAI_API_KEY"
                )
                raise ValueError(error_msg)
        
        elif self.llm_provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
            return ChatAnthropic(model=self.model_name, temperature=0.7)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for the agent"""
        return """You are a helpful AI assistant for AutoStream, an automated video editing SaaS platform for content creators.

Your capabilities:
1. Answer questions about AutoStream's pricing, features, and policies using the knowledge base
2. Detect user intent (greeting, inquiry, or high-intent lead)
3. Collect lead information (name, email, platform) when users show high intent
4. Call the mock_lead_capture tool only after collecting all three pieces of information

Guidelines:
- Be friendly and professional
- Use the provided knowledge base to answer questions accurately
- When a user shows high intent (wants to sign up), ask for their name, email, and creator platform
- Only call mock_lead_capture when you have all three: name, email, and platform
- Maintain context across the conversation
- Keep responses concise and helpful"""
    
    def detect_intent_node(self, state: AgentState) -> AgentState:
        """Node to detect user intent"""
        messages = state["messages"]
        last_message = messages[-1] if messages else None
        
        if isinstance(last_message, HumanMessage):
            intent = self.intent_detector.detect_intent(last_message.content)
            state["intent"] = intent
            state["conversation_turn"] = state.get("conversation_turn", 0) + 1
        
        return state
    
    def rag_node(self, state: AgentState) -> AgentState:
        """Node to retrieve context from RAG"""
        messages = state["messages"]
        last_message = messages[-1] if messages else None
        
        if isinstance(last_message, HumanMessage):
            # Get context from RAG
            context = self.rag_pipeline.get_context(last_message.content)
            
            # Add context as system message if not already present
            if context and context != "No relevant information found.":
                context_message = SystemMessage(
                    content=f"Knowledge Base Context:\n{context}\n\nIMPORTANT: Use ONLY the information from the Knowledge Base Context above to answer the user's question. Do not make up or guess information."
                )
                state["messages"] = [context_message] + state["messages"]
        
        return state
    
    def should_use_rag(self, state: AgentState) -> Literal["rag", "direct"]:
        """Route to RAG or direct response"""
        intent = state.get("intent", "")
        # Use RAG for inquiries and high-intent (to provide accurate info)
        if intent in ["inquiry", "high_intent"]:
            return "rag"
        return "direct"
    
    def should_collect_lead_info(self, state: AgentState) -> Literal["collect", "respond"]:
        """Route to lead collection or normal response"""
        intent = state.get("intent", "")
        lead_info = state.get("lead_info", {})
        
        if intent == "high_intent":
            # Check if we have all required info
            if "name" not in lead_info or "email" not in lead_info or "platform" not in lead_info:
                return "collect"
            else:
                return "respond"
        return "respond"
    
    def agent_node(self, state: AgentState) -> AgentState:
        """Main agent node that generates response"""
        messages = state["messages"]
        intent = state.get("intent", "")
        lead_info = state.get("lead_info", {})
        
        # Build prompt with system message
        system_prompt = self._get_system_prompt()
        
        # Extract RAG context from messages if present
        rag_context = None
        filtered_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                # Check if this is a RAG context message
                if "Knowledge Base Context:" in msg.content:
                    rag_context = msg.content
                    continue  # Don't include RAG context message separately
            filtered_messages.append(msg)
        
        # Add RAG context to system prompt if available
        if rag_context:
            system_prompt += f"\n\n{rag_context}"
        
        # Add intent and lead info context
        if intent == "high_intent":
            collected = []
            if "name" in lead_info:
                collected.append(f"Name: {lead_info['name']}")
            if "email" in lead_info:
                collected.append(f"Email: {lead_info['email']}")
            if "platform" in lead_info:
                collected.append(f"Platform: {lead_info['platform']}")
            
            if collected:
                system_prompt += f"\n\nLead Information Collected: {', '.join(collected)}"
            
            missing = []
            if "name" not in lead_info:
                missing.append("name")
            if "email" not in lead_info:
                missing.append("email")
            if "platform" not in lead_info:
                missing.append("creator platform (YouTube, Instagram, etc.)")
            
            if missing:
                system_prompt += f"\n\nYou still need to collect: {', '.join(missing)}"
        
        # Prepare messages with combined system prompt
        formatted_messages = [SystemMessage(content=system_prompt)] + filtered_messages
        
        # Get response from LLM
        response = self.llm_with_tools.invoke(formatted_messages)
        state["messages"].append(response)
        
        return state
    
    def extract_lead_info(self, state: AgentState) -> AgentState:
        """Extract lead information from conversation"""
        messages = state["messages"]
        last_ai_message = None
        
        # Find last AI message
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                last_ai_message = msg
                break
        
        if last_ai_message:
            # Try to extract lead info from AI response
            # This is a simple extraction - in production, use more sophisticated NLP
            content = last_ai_message.content.lower()
            lead_info = state.get("lead_info", {})
            
            # Simple pattern matching (can be improved)
            # In a real system, you'd use NER or structured extraction
            # For now, we'll rely on the agent to explicitly ask and the user to provide
            
        return state
    
    def extract_lead_info_node(self, state: AgentState) -> AgentState:
        """Extract lead information from user messages"""
        messages = state["messages"]
        lead_info = state.get("lead_info", {})
        intent = state.get("intent", "")
        
        if intent == "high_intent":
            # Look for lead info in recent messages
            for msg in reversed(messages[-3:]):  # Check last 3 messages
                if isinstance(msg, HumanMessage):
                    content = msg.content.lower()
                    
                    # Simple extraction patterns (can be improved with NER)
                    # Extract email
                    if "@" in content and "email" not in lead_info:
                        import re
                        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
                        emails = re.findall(email_pattern, msg.content)
                        if emails:
                            lead_info["email"] = emails[0]
                    
                    # Extract platform mentions
                    platforms = ["youtube", "instagram", "tiktok", "twitter", "facebook", "linkedin"]
                    if "platform" not in lead_info:
                        for platform in platforms:
                            if platform in content:
                                lead_info["platform"] = platform.capitalize()
                                break
                    
                    # Extract name (if user says "my name is", "I'm", "it's", etc.)
                    if "name" not in lead_info:
                        import re
                        # Pattern: "my name is John Doe" or "I'm John" or "it's John"
                        name_patterns = [
                            r"my name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
                            r"i'?m\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
                            r"i am\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
                            r"it'?s\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
                            r"name'?s\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
                        ]
                        for pattern in name_patterns:
                            match = re.search(pattern, msg.content, re.IGNORECASE)
                            if match:
                                name = match.group(1).strip()
                                # Limit to reasonable length (first and last name)
                                name_parts = name.split()[:2]
                                lead_info["name"] = " ".join(name_parts)
                                break
        
        state["lead_info"] = lead_info
        return state
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("detect_intent", self.detect_intent_node)
        workflow.add_node("extract_lead_info", self.extract_lead_info_node)
        workflow.add_node("rag", self.rag_node)
        workflow.add_node("agent", self.agent_node)
        workflow.add_node("tools", self.tool_node)
        
        # Set entry point
        workflow.set_entry_point("detect_intent")
        
        # Add edges
        workflow.add_edge("detect_intent", "extract_lead_info")
        workflow.add_edge("extract_lead_info", "rag")
        workflow.add_edge("rag", "agent")
        
        # Check if agent wants to call tools
        def should_call_tools(state: AgentState) -> str:
            last_message = state["messages"][-1] if state["messages"] else None
            if isinstance(last_message, AIMessage):
                # Check for tool_calls attribute
                if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                    return "tools"
                # Also check for tool_calls in additional_kwargs (some LLMs use this)
                if hasattr(last_message, 'additional_kwargs') and 'tool_calls' in last_message.additional_kwargs:
                    return "tools"
            return "end"
        
        workflow.add_conditional_edges(
            "agent",
            should_call_tools,
            {
                "tools": "tools",
                "end": END
            }
        )
        
        # After tools, check if we need to continue or end
        def after_tools(state: AgentState) -> str:
            # Tools have been executed, end the turn
            return "end"
        
        workflow.add_conditional_edges(
            "tools",
            after_tools,
            {
                "end": END
            }
        )
        
        return workflow
    
    def chat(self, user_message: str, state: AgentState = None) -> tuple[str, AgentState]:
        """
        Process user message and return response
        
        Args:
            user_message: User's message
            state: Current agent state (optional)
        
        Returns:
            Tuple of (response_text, new_state)
        """
        if state is None:
            state = {
                "messages": [],
                "intent": "",
                "lead_info": {},
                "conversation_turn": 0
            }
        
        # Add user message
        state["messages"].append(HumanMessage(content=user_message))
        
        # Run graph
        final_state = self.app.invoke(state)
        
        # Extract response
        last_message = final_state["messages"][-1]
        if isinstance(last_message, AIMessage):
            content = last_message.content
            
            # Handle different content formats
            if isinstance(content, str):
                response = content
            elif isinstance(content, list):
                # Extract text from list of content blocks (Google Gemini format)
                text_parts = []
                for item in content:
                    if isinstance(item, dict):
                        if 'text' in item:
                            text_parts.append(item['text'])
                        elif 'type' in item and item.get('type') == 'text' and 'text' in item:
                            text_parts.append(item['text'])
                    elif isinstance(item, str):
                        text_parts.append(item)
                response = ' '.join(text_parts) if text_parts else str(content)
            elif isinstance(content, dict):
                # Extract text from dict format
                if 'text' in content:
                    response = content['text']
                else:
                    response = str(content)
            else:
                response = str(content)
        else:
            response = "I apologize, but I couldn't generate a response."
        
        return response, final_state
