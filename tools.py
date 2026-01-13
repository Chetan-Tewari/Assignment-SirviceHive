"""
Tool Functions for the Agent
"""
from typing import Dict, Any


def mock_lead_capture(name: str, email: str, platform: str) -> Dict[str, Any]:
    """
    Mock lead capture function
    
    Args:
        name: User's name
        email: User's email
        platform: Creator platform (YouTube, Instagram, etc.)
    
    Returns:
        Dictionary with capture status and details
    """
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    
    return {
        "status": "success",
        "message": f"Lead captured successfully: {name}, {email}, {platform}",
        "lead": {
            "name": name,
            "email": email,
            "platform": platform
        }
    }


def get_lead_capture_tool_description() -> str:
    """Get description of lead capture tool for LLM"""
    return """mock_lead_capture(name: str, email: str, platform: str)
    
Captures a lead with the following information:
- name: User's full name
- email: User's email address
- platform: Creator platform (e.g., YouTube, Instagram, TikTok, etc.)

This function should only be called when all three pieces of information have been collected from the user.
Returns a success message confirming the lead capture."""
