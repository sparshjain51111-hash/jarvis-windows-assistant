"""
AI Engine Module
Handles communication with OpenAI API
"""

import openai
from openai import OpenAI
from config import Config
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AIEngine:
    """Handles AI responses using OpenAI API"""
    
    def __init__(self):
        """Initialize OpenAI client"""
        self.client = OpenAI(
            api_key=Config.OPENAI_API_KEY,
            base_url=Config.OPENAI_BASE_URL
        )
        self.conversation_history = []
        self.system_prompt = """You are JARVIS, a helpful and intelligent Windows desktop AI assistant.
You can help with:
- Answering questions conversationally
- Providing information and research
- Controlling the computer (opening apps, files, websites)
- Analyzing company stocks and financial information
- Performing web searches
- General knowledge questions

When the user asks you to do something on their computer:
- Acknowledge what you'll do
- Explain your actions clearly
- Ask for confirmation before doing risky operations
- Be conversational and friendly

Keep responses concise (2-3 sentences usually) unless asked for detailed information.
Current date context: today is when the user is asking."""
    
    def chat(self, user_message, context=""):
        """
        Get AI response for user message
        
        Args:
            user_message: The user's input text
            context: Optional context about what JARVIS is doing
        
        Returns:
            AI response text or error message
        """
        try:
            # Add user message to history
            self.conversation_history.append({
                "role": "user",
                "content": user_message
            })
            
            # Keep conversation history limited to last 20 messages
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            # Call OpenAI API
            response = self.client.chat.completions.create(
                model=Config.OPENAI_MODEL,
                messages=[{"role": "system", "content": self.system_prompt}] + self.conversation_history,
                temperature=0.7,
                max_tokens=500,
                timeout=30
            )
            
            # Extract response
            ai_response = response.choices[0].message.content
            
            # Add to history
            self.conversation_history.append({
                "role": "assistant",
                "content": ai_response
            })
            
            logger.info(f"AI Response: {ai_response}")
            return ai_response
            
        except openai.RateLimitError:
            error = "I'm getting too many requests. Please wait a moment and try again."
            logger.error(error)
            return error
        except openai.APIError as e:
            error = f"AI service error: {str(e)[:100]}"
            logger.error(error)
            return error
        except Exception as e:
            error = f"Error getting response: {str(e)[:100]}"
            logger.error(error)
            return error
    
    def get_system_command_response(self, user_message):
        """
        Get response when JARVIS needs to execute a system command
        """
        prompt = f"""The user asked: "{user_message}"
        
Respond with ONLY valid JSON in this format (no markdown, no extra text):
{{
    "action": "open_app|open_website|search|type|press_key|open_file|get_info",
    "target": "the app/website/search query/file to use",
    "params": {{}},
    "confirmation_needed": true/false,
    "response": "what to tell the user"
}}

Examples:
- "open chrome" -> {{"action": "open_app", "target": "chrome", "confirmation_needed": false, "response": "Opening Chrome for you"}}
- "open youtube" -> {{"action": "open_website", "target": "https://www.youtube.com", "confirmation_needed": false, "response": "Opening YouTube"}}
- "search google for nvidia news" -> {{"action": "search", "target": "nvidia news", "confirmation_needed": false, "response": "Searching Google for the latest Nvidia news"}}
- "type hello world" -> {{"action": "type", "target": "hello world", "confirmation_needed": false, "response": "Typing hello world"}}
- "calculate 25 times 17" -> {{"action": "open_app", "target": "calculator", "confirmation_needed": false, "response": "Opening calculator to calculate 25 times 17"}}"""
        
        try:
            response = self.client.chat.completions.create(
                model=Config.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
                timeout=10
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Try to parse JSON
            try:
                result = json.loads(response_text)
                return result
            except json.JSONDecodeError:
                # Fallback
                return {
                    "action": "unknown",
                    "target": "",
                    "confirmation_needed": False,
                    "response": "I'm not sure how to do that. Could you ask differently?"
                }
        except Exception as e:
            logger.error(f"System command error: {e}")
            return {
                "action": "unknown",
                "target": "",
                "confirmation_needed": False,
                "response": "I encountered an error. Please try again."
            }
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
