# AutoStream Conversational AI Agent

A sophisticated conversational AI agent built for AutoStream, an automated video editing SaaS platform. This agent demonstrates intent detection, RAG-powered knowledge retrieval, and intelligent lead capture capabilities.

## Project Overview

This project implements a **Social-to-Lead Agentic Workflow** that:
1. **Identifies user intent** (greeting, inquiry, or high-intent lead)
2. **Answers questions** using RAG (Retrieval-Augmented Generation) from a local knowledge base
3. **Captures leads** when users show high purchase intent
4. **Maintains conversation state** across multiple turns

## Architecture

### Why LangGraph?

I chose **LangGraph** over AutoGen for this project because:

1. **State Management**: LangGraph provides built-in state management through TypedDict schemas, making it easy to track conversation context, intent, and lead information across multiple turns. This is crucial for maintaining context in a 5-6 turn conversation.

2. **Workflow Control**: LangGraph's graph-based architecture allows for explicit control flow between nodes (intent detection → RAG retrieval → agent response → tool execution), making the agent's reasoning process transparent and debuggable.

3. **Tool Integration**: LangGraph seamlessly integrates with LangChain's tool system, allowing the agent to call functions like `mock_lead_capture` when appropriate conditions are met.

4. **Flexibility**: The conditional edges in LangGraph enable dynamic routing based on conversation state (e.g., routing to lead collection vs. normal response based on intent).

### State Management

The agent uses a `TypedDict`-based state schema (`AgentState`) that tracks:
- **messages**: Conversation history (maintains context across 5-6 turns)
- **intent**: Current user intent (greeting, inquiry, high_intent)
- **lead_info**: Collected lead information (name, email, platform)
- **conversation_turn**: Turn counter for state management

State is passed through the graph nodes, ensuring each component has access to the full conversation context. The LangGraph framework automatically manages state updates and message history.

### Components

1. **Intent Detector** (`intent_detector.py`): Uses LLM to classify user messages into three categories
2. **RAG Pipeline** (`rag_pipeline.py`): Vector store (FAISS) with sentence transformers for knowledge retrieval
3. **Agent** (`agent.py`): LangGraph-based agent with state management and tool calling
4. **Tools** (`tools.py`): Lead capture function that triggers when all information is collected
5. **Knowledge Base** (`knowledge_base.json`): Local JSON file containing AutoStream pricing, features, and policies

### Workflow

```
User Message → Intent Detection → Lead Info Extraction → RAG Retrieval → Agent Response → Tool Execution (if needed)
```

## Setup Instructions

### Prerequisites

- Python 3.9 or higher
- Virtual environment (recommended)

### Installation

1. **Create and activate virtual environment**:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up API keys**:

Choose one of the following LLM providers and set the corresponding environment variable:

**Option 1: OpenAI (GPT-4o-mini)**
```bash
export OPENAI_API_KEY='your-openai-api-key'
export LLM_PROVIDER='openai'
export OPENAI_MODEL='gpt-4o-mini'
```

**Option 2: Google (Gemini 1.5 Flash)**
```bash
export GOOGLE_API_KEY='your-google-api-key'
export LLM_PROVIDER='google'
export GOOGLE_MODEL='gemini-2.5-flash'
```

**Option 3: Anthropic (Claude 3 Haiku)**
```bash
export ANTHROPIC_API_KEY='your-anthropic-api-key'
export LLM_PROVIDER='anthropic'
export ANTHROPIC_MODEL='claude-3-haiku-20240307'
```

Alternatively, create a `.env` file:
```
OPENAI_API_KEY=your-key-here
LLM_PROVIDER=openai
```

4. **Run the application**:
```bash
python main.py
```

## Usage

Once the application starts, you can interact with the agent:

- **Ask about pricing**: "Tell me about your pricing"
- **Ask about features**: "What features do you offer?"
- **Show high intent**: "I want to sign up for the Pro plan"
- **Commands**:
  - `help` - Show available commands
  - `reset` - Start a new conversation
  - `quit` or `exit` - Exit the application

### Example Conversation

```
You: Hi, tell me about your pricing.

Agent: [Retrieves pricing from knowledge base]
        AutoStream offers two pricing plans:
        - Basic Plan: $29/month (10 videos/month, 720p resolution)
        - Pro Plan: $79/month (Unlimited videos, 4K resolution, AI captions)

You: That sounds good, I want to try the Pro plan for my YouTube channel.

Agent: [Detects high intent, starts lead collection]
        Great! I'd be happy to help you get started with the Pro plan.
        To proceed, I'll need a few details:
        - Your name
        - Your email address
        - Your creator platform (I see you mentioned YouTube)

You: My name is John Doe and my email is john@example.com

Agent: [Collects name and email, calls mock_lead_capture]
        Lead captured successfully: John Doe, john@example.com, YouTube
        Thank you! Your lead has been captured. Our team will reach out shortly.
```

## WhatsApp Deployment Question

### How to Integrate with WhatsApp Using Webhooks

To deploy this agent on WhatsApp, you would need to:

1. **Set up WhatsApp Business API**:
   - Register for WhatsApp Business API through Meta (Facebook) or use a provider like Twilio
   - Obtain API credentials and webhook verification token

2. **Create a Webhook Server**:
   - Build a Flask/FastAPI server that receives POST requests from WhatsApp
   - Endpoint: `/webhook` to receive incoming messages
   - Endpoint: `/webhook/verify` for WhatsApp webhook verification (GET request with `hub.verify_token` and `hub.challenge`)

3. **Message Processing**:
   - Extract user message from WhatsApp webhook payload (`messages[0].text.body`)
   - Pass message to the AutoStream agent
   - Get agent response and send back via WhatsApp API

4. **State Management**:
   - Use WhatsApp phone number as unique identifier for conversation state
   - Store state in Redis or database (phone_number → AgentState mapping)
   - Load state before each agent call, save after response

5. **Implementation Example**:
```python
from flask import Flask, request, jsonify
from agent import AutoStreamAgent
import redis

app = Flask(__name__)
agent = AutoStreamAgent()
redis_client = redis.Redis()

@app.route('/webhook', methods=['POST'])
def webhook():
    data = request.json
    phone_number = data['entry'][0]['changes'][0]['value']['messages'][0]['from']
    message = data['entry'][0]['changes'][0]['value']['messages'][0]['text']['body']
    
    # Load state
    state = redis_client.get(phone_number) or None
    
    # Get response
    response, new_state = agent.chat(message, state)
    
    # Save state
    redis_client.set(phone_number, new_state)
    
    # Send response via WhatsApp API
    send_whatsapp_message(phone_number, response)
    
    return jsonify({'status': 'ok'})
```

6. **Deployment**:
   - Deploy server on cloud platform (AWS, GCP, Azure)
   - Use HTTPS (required by WhatsApp)
   - Set webhook URL in WhatsApp Business API settings
   - Handle rate limiting and error cases

## Project Structure

```
.
├── agent.py                 # LangGraph agent with state management
├── intent_detector.py       # Intent classification module
├── rag_pipeline.py          # RAG pipeline for knowledge retrieval
├── tools.py                 # Tool functions (lead capture)
├── main.py                  # Main application entry point
├── knowledge_base.json      # AutoStream knowledge base
├── knowledge_base.md        # Markdown version of knowledge base
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── DEMO_SCRIPT.md           # Demo video script and conversation examples
└── venv/                    # Virtual environment (not in repo)
```

## Demo Video Requirements

A 2-3 minute screen recording demonstrating:

1. ✅ **Agent answering a pricing question** - Shows RAG-powered knowledge retrieval
2. ✅ **Agent detecting high-intent** - Demonstrates intent classification working correctly
3. ✅ **Agent collecting user details** - Shows lead information collection (name, email, platform)
4. ✅ **Successful lead capture using the mock tool** - Demonstrates `mock_lead_capture()` execution

See `DEMO_SCRIPT.md` for a complete demo script and conversation flow example.

## Evaluation Criteria Coverage

✅ **Agent reasoning & intent detection**: Implemented with LLM-based classifier  
✅ **Correct use of RAG**: FAISS vector store with sentence transformers  
✅ **Clean state management**: LangGraph TypedDict state schema  
✅ **Proper tool calling logic**: Tool execution only after collecting all lead info  
✅ **Code clarity & structure**: Modular design with clear separation of concerns  
✅ **Real-world deployability**: Production-ready architecture with error handling

## License

This project is created for the ServiceHive Machine Learning Intern Assignment.
