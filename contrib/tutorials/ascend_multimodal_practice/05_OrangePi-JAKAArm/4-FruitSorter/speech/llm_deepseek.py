# speech/llm_deepseek.py
"""DeepSeek Large Language Model (LLM) module (intent parsing + multi-turn dialogue).

This module wraps interactions with the official DeepSeek API, providing two capabilities:
    1. parse_intent(text): parse natural-language commands into structured intent JSON for arm scheduling
    2. chat(text): multi-turn open dialogue (enabling the robotic arm to understand complex commands)

Design principles:
    - Decoupled from huawei_voice.py: speech (ASR/TTS) is handled by Huawei Cloud SIS, language understanding by DeepSeek.
    - Graceful degradation: falls back to local keyword rules when DEEPSEEK_API_KEY is absent.
    - Compatible with intent dispatching in start.py: parse_intent returns {intent, fruit, response}.

Dependencies:
    pip install openai python-dotenv

Configuration (.env):
    DEEPSEEK_API_KEY=your_Key (obtain from https://platform.deepseek.com/)
    DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
    DEEPSEEK_MODEL=deepseek-v4-flash
"""
import os
import json

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ============ Configuration ============
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

# Supported fruits (consistent with huawei_voice.py)
FRUITS_CN2EN = {
    "avocado": "cavocado",
    "lemon": "lemon",
    "pear": "pear",
    "ya pear": "pear",
    "mango": "mango",
    "persimmon": "persimmon",
}

# System prompt for intent parsing (shares the same intent schema with huawei_voice.py)
_INTENT_SYSTEM_PROMPT = """You are the intelligent control hub of a fruit-sorting robotic arm. Users issue spoken commands,
and you must parse each command into an executable system intent. Output only a single JSON object with no extra text.

Supported intents:
- camera_calib: 9-point camera calibration
- arm_calib: 9-point robotic arm calibration
- eyehand_calib: hand-eye calibration
- detect: open the camera to detect fruits
- pick: grasp a specific fruit (the fruit field must be provided)
- status: query current system status
- chat: open dialogue (everyday conversation not covered by the above commands)
- quit: exit the system
- unknown: unrecognizable

Valid values for fruit (English): cavocado (avocado), lemon, pear (pear / ya pear), mango, persimmon.

Output JSON format:
{"intent": "intent_name", "fruit": "optional-fruit-class-name", "response": "concise English reply within 30 words"}

Examples:
Command: Help me grab a mango     -> {"intent":"pick","fruit":"mango","response":"Okay, starting to grab the mango"}
Command: What can you do now      -> {"intent":"chat","response":"I can control the robotic arm to grasp fruits using vision, speech, and an LLM"}
Command: Exit                     -> {"intent":"quit","response":"Okay, goodbye"}

Current user command:"""

# System prompt for multi-turn dialogue (persona: fruit-sorting robotic arm assistant)
_CHAT_SYSTEM_PROMPT = """You are an intelligent assistant for a fruit-sorting robotic arm deployed on an Orange Pi (Ascend 310 NPU).
Your capabilities:
1. Vision: recognize 5 fruit classes (avocado, lemon, pear, mango, persimmon) via camera + YOLO model
2. Speech: speech recognition and voice playback via Huawei Cloud SIS
3. Grasping: pick the specified fruit with the JAKA robotic arm and place it in the target area

Users may ask you various questions; reply concisely and helpfully (within 100 words).
If a user wants to pick a fruit, remind them to simply say "grab <fruit>"."""


class DeepSeekLLM:
    """DeepSeek Large Language Model wrapper: intent parsing + multi-turn dialogue."""

    def __init__(self):
        self._client = None
        self._chat_history = [{"role": "system", "content": _CHAT_SYSTEM_PROMPT}]
        self._ready = bool(DEEPSEEK_API_KEY)

        if not self._ready:
            print("[LLM] DEEPSEEK_API_KEY not configured; using local rules for intent parsing")
            return
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
            print(f"[LLM] DeepSeek ready (model: {DEEPSEEK_MODEL})")
        except Exception as e:
            print(f"[LLM] DeepSeek initialization failed, falling back to local rules: {e}")
            self._client = None
            self._ready = False

    @property
    def ready(self):
        return self._ready and self._client is not None

    # ---------------- Intent Parsing (for dispatcher) ----------------
    def parse_intent(self, text):
        """Parse natural language into {intent, fruit, response}."""
        if not text:
            return {"intent": "unknown", "response": "Could not hear clearly, please repeat"}

        if self.ready:
            result = self._parse_intent_llm(text)
            if result is not None:
                return self._normalize(result, text)

        return self._parse_rule(text)

    def _parse_intent_llm(self, text):
        """Perform intent parsing with DeepSeek."""
        try:
            resp = self._client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": _INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=0.1,
                stream=False,
            )
            content = resp.choices[0].message.content
            start = content.find("{")
            end = content.rfind("}") + 1
            if start == -1 or end == 0:
                return None
            return json.loads(content[start:end])
        except Exception as e:
            print(f"[LLM] DeepSeek intent parsing failed, falling back to rules: {e}")
            return None

    # ---------------- Multi-Turn Dialogue (open conversation) ----------------
    def chat(self, text):
        """Multi-turn dialogue returning assistant reply text while maintaining history."""
        if not self.ready:
            return "(LLM not configured; dialogue unavailable. Please set DEEPSEEK_API_KEY in .env)"

        self._chat_history.append({"role": "user", "content": text})
        # Limit history length to avoid exceeding token limits (keep system + last 10 turns)
        if len(self._chat_history) > 21:
            self._chat_history = [self._chat_history[0]] + self._chat_history[-20:]

        try:
            resp = self._client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=self._chat_history,
                temperature=0.7,
                stream=False,
            )
            reply = resp.choices[0].message.content.strip()
            self._chat_history.append({"role": "assistant", "content": reply})
            return reply
        except Exception as e:
            print(f"[LLM] Dialogue failed: {e}")
            return f"Dialogue error: {e}"

    def reset_chat(self):
        """Reset dialogue history."""
        self._chat_history = [{"role": "system", "content": _CHAT_SYSTEM_PROMPT}]

    # ---------------- Helper Methods ----------------
    @staticmethod
    def _normalize(result, text):
        """Normalize LLM output."""
        intent = result.get("intent", "unknown")
        fruit = result.get("fruit")
        if fruit:
            fruit = fruit.strip().lower()
            fruit = FRUITS_CN2EN.get(fruit, fruit)
            result["fruit"] = fruit
        result["intent"] = intent
        if not result.get("response"):
            result["response"] = "Okay"
        return result

    @staticmethod
    def _parse_rule(text):
        """Local keyword rules (offline fallback)."""
        t = text.lower()
        if ("camera" in t or "webcam" in t) and ("calib" in t or "calibrate" in t):
            return {"intent": "camera_calib", "response": "Starting camera calibration"}
        if ("arm" in t or "robot" in t) and ("calib" in t or "calibrate" in t):
            return {"intent": "arm_calib", "response": "Starting robotic arm calibration"}
        if "hand-eye" in t or "hand eye" in t or "eyehand" in t or "affine" in t or "matrix" in t:
            return {"intent": "eyehand_calib", "response": "Starting hand-eye calibration"}
        if "quit" in t or "exit" in t or "bye" in t or "goodbye" in t or "close" in t or "shutdown" in t:
            return {"intent": "quit", "response": "Okay, goodbye"}
        pick_keywords = ["pick", "grab", "grasp", "take", "get", "want", "give me", "fetch"]
        if any(k in t for k in pick_keywords):
            for cn, en in FRUITS_CN2EN.items():
                if cn in t:
                    return {"intent": "pick", "fruit": en, "response": f"Starting to grab {cn}"}
        if "camera" in t or "detect" in t or "scan" in t or "look" in t or "check" in t:
            return {"intent": "detect", "response": "Opening camera to start detection"}
        if "status" in t or "what can you do" in t or "capabilities" in t or "features" in t:
            return {"intent": "chat", "response": "I can control the robotic arm to grasp fruits using vision, speech, and an LLM"}
        return {"intent": "chat", "response": "Sorry, I did not understand. Try saying 'grab mango' or 'open camera'"}


# Self-test
if __name__ == "__main__":
    llm = DeepSeekLLM()
    print("\n===== Intent Parsing Test =====")
    for s in ["Help me grab a mango", "I want a lemon", "Camera calibration", "Exit", "What is your name"]:
        print(f"  '{s}' -> {llm.parse_intent(s)}")

    print("\n===== Multi-Turn Dialogue Test =====")
    if llm.ready:
        for s in ["Hello", "What can you do?", "Help me grab an avocado"]:
            reply = llm.chat(s)
            print(f"  User: {s}\n  Assistant: {reply}\n")