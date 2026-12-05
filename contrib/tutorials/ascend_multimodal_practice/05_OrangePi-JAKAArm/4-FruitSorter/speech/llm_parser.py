# speech/llm_parser.py
import json
import os

# Use LLM mode by default
USE_LLM = True

# Read API Key from environment variables (configure ERNIE_BOT_API_KEY in .env, obtained from Baidu AI Studio)
ERNIE_BOT_API_KEY = os.getenv("ERNIE_BOT_API_KEY", "")

class LLMParser:
    def __init__(self):
        self.bot = None

        if USE_LLM and not ERNIE_BOT_API_KEY:
            print("[LLMParser] ERNIE_BOT_API_KEY not configured (.env); ERNIE Bot LLM unavailable")
            print("Falling back to rule-based mode")
            self.bot = None
            return

        if USE_LLM:
            try:
                # Proper import style for erniebot 0.5.9
                import erniebot
                
                # Set API Key
                erniebot.api_type = "aistudio"  # Use AI Studio
                erniebot.access_token = ERNIE_BOT_API_KEY
                
                print("[LLMParser] Initializing ERNIE Bot LLM...")
                
                # Quick availability test
                response = erniebot.ChatCompletion.create(
                    model="ernie-3.5",
                    messages=[{"role": "user", "content": "Give a brief one-sentence welcome to the user"}],
                    stream=False
                )
                
                print(f"[LLMParser] ERNIE Bot LLM initialized successfully: {response['result']}")
                self.bot = erniebot
                
            except ImportError as e:
                print(f"[LLMParser] Failed to import erniebot library: {e}")
                print("Please install: pip install erniebot")
                self.bot = None
            except Exception as e:
                print(f"[LLMParser] LLM initialization failed: {e}")
                print("Falling back to rule-based mode")
                self.bot = None
        else:
            print("[LLMParser] Using rule-based mode")
            self.bot = None
    
    def parse(self, text: str):
        print(f"[LLMParser] Parsing text: '{text}'")
        
        if USE_LLM and self.bot:
            return self._parse_llm(text)
        else:
            return self._parse_rule(text)
    
    # ---------- Rule-based Mode ----------
    def _parse_rule(self, text: str):
        text = text.lower()
        
        # Hand-eye calibration related
        if "camera" in text and ("calib" in text or "calibrate" in text):
            return {"intent": "camera_calib"}
        if "webcam" in text and ("calib" in text or "calibrate" in text):
            return {"intent": "camera_calib"}
        if ("arm" in text or "robot" in text) and ("calib" in text or "calibrate" in text):
            return {"intent": "arm_calib"}
        if "hand-eye" in text or "hand eye" in text or "eyehand" in text or "affine" in text or "mapping" in text:
            return {"intent": "eyehand_calib"}
        
        # Fruit grasping - supports multiple phrasings
        FRUITS = {
            "apple": "apple",
            "banana": "banana",
            "pear": "pear",
            "ya pear": "pear",
            "mandarin": "mandarin",
            "orange": "mandarin",
            "lemon": "lemon",
            "mango": "mango",
            "strawberry": "strawberry",
            "avocado": "avocado",
            "pomegranate": "pomegranate",
            "persimmon": "persimmon"
        }
        
        # Check whether a grasping keyword is present
        pick_keywords = ["pick", "grab", "grasp", "take", "get", "want", "give me"]
        has_pick_keyword = any(keyword in text for keyword in pick_keywords)
        
        if has_pick_keyword:
            for chinese_name, english_name in FRUITS.items():
                if chinese_name in text:
                    return {"intent": "pick", "fruit": english_name}
        
        # Target area calibration commands
        if "target area" in text or "basket position" in text or "basket calibration" in text:
            return {"intent": "calib_target_area"}
        
        return {"intent": "unknown"}
    
    # ---------- LLM Mode ----------
    def _parse_llm(self, text: str):
        try:
            # System prompt
            system_prompt = """You are a robotic arm control agent running on an Orange Pi.
You may only accomplish tasks by calling functions; fabricating nonexistent actions is strictly forbidden.

Supported system functions:
- camera_calib(): run 9-point camera calibration
- arm_calib(): run 9-point robotic arm calibration
- eyehand_calib(): compute hand-eye affine transformation matrix
- pick_fruit(fruit): grasp the specified fruit and place it in a basket (fruit parameter: apple, banana, pear, mandarin, lemon, mango, strawberry, avocado, pomegranate, persimmon)
- calib_target_area(): manually calibrate the 4 basket positions

Note: pick_fruit executes the full pipeline: detect fruit → grasp → place into the first basket → reset arm

Rules:
1. Users may speak informally or unclearly, yet the semantic intent is clear
2. Output must be in JSON format
3. function is a list of function calls (at most one)
4. response is a brief reply of no more than 20 words

Output format:
{
  "function": ["function_name(arg)"],
  "response": "brief reply"
}

Examples:
Command: Start camera calibration
Output:
{
  "function": ["camera_calib()"],
  "response": "Starting 9-point camera calibration"
}

Command: Grab an apple
Output:
{
  "function": ["pick_fruit(apple)"],
  "response": "Starting to grab the apple"
}

Command: Help me take a banana
Output:
{
  "function": ["pick_fruit(banana)"],
  "response": "Starting to grab the banana"
}

Current command:"""
            
            messages = [
                {"role": "user", "content": system_prompt + text}
            ]
            
            response = self.bot.ChatCompletion.create(
                model="ernie-3.5",
                messages=messages,
                temperature=0.1,  # Low temperature for higher determinism
                stream=False
            )
            
            result_text = response['result']
            print(f"[LLMParser] Raw LLM response: {result_text}")
            
            # Extract JSON block
            try:
                # Attempt to locate JSON start and end
                start_idx = result_text.find('{')
                end_idx = result_text.rfind('}') + 1
                
                if start_idx != -1 and end_idx != 0:
                    json_str = result_text[start_idx:end_idx]
                    data = json.loads(json_str)
                    
                    # Extract intent
                    if "function" in data and data["function"]:
                        func_call = data["function"][0]
                        
                        # Parse function call
                        if func_call.startswith("pick_fruit("):
                            # Extract fruit name
                            fruit = func_call.split("(")[1].split(")")[0].replace("'", "").replace('"', '')
                            return {"intent": "pick", "fruit": fruit}
                        elif func_call.startswith("camera_calib()"):
                            return {"intent": "camera_calib"}
                        elif func_call.startswith("arm_calib()"):
                            return {"intent": "arm_calib"}
                        elif func_call.startswith("eyehand_calib()"):
                            return {"intent": "eyehand_calib"}
                        elif func_call.startswith("calib_target_area()"):
                            return {"intent": "calib_target_area"}
                
            except json.JSONDecodeError as e:
                print(f"[LLMParser] JSON parsing failed: {e}, raw text: {result_text}")
            
            # Fall back to rule-based mode if JSON parsing fails
            print("[LLMParser] Falling back to rule-based mode")
            return self._parse_rule(text)
            
        except Exception as e:
            print(f"[LLMParser] LLM call failed: {e}")
            # Fall back to rule-based mode
            return self._parse_rule(text)

# Test function
def test():
    parser = LLMParser()
    
    test_cases = [
        "Grab an apple",
        "Help me take a banana",
        "I want a pear",
        "Give me a strawberry",
        "Get a mango",
        "Camera calibration",
        "Target area calibration"
    ]
    
    print("Testing LLM parser:")
    for text in test_cases:
        result = parser.parse(text)
        print(f"  '{text}' -> {result}")

if __name__ == "__main__":
    test()