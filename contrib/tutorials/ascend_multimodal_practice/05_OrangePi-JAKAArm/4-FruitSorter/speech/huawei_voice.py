# speech/huawei_voice.py
"""Huawei Cloud Speech Interaction Module (ASR speech recognition + TTS speech synthesis + intent parsing).

This module encapsulates listening, speaking, and understanding into a standalone
VoiceAssistant class called by start.py as the voice interface for the robotic arm
fruit-sorting system.

Design principles:
    - Speech functionality is decoupled in this file without modifying any core
      functional code (calibration / grasping / vision).
    - All external dependencies (Huawei Cloud SIS, SpeechRecognition, OpenAI, playsound)
      implement graceful degradation: if any dependency is missing, only that part
      degrades so the overall program does not crash, facilitating local debugging.

Technical reference: 2. Huawei Speech SDK/speech_llms/Speech&OCR.ipynb
    - ASR: Huawei Cloud Short Sentence Recognition sasr (chinese_16k_general)
    - TTS: Huawei Cloud Text-to-Speech tts (preset voice)
    - Recording: SpeechRecognition + microphone, converted to 16 kHz / 16-bit
    - Intent parsing: official DeepSeek API (via the llm_deepseek.py module)

Dependencies:
    pip install SpeechRecognition pyaudio playsound==1.2.2 python-dotenv openai
    Huawei Cloud SIS SDK (see 2. Huawei Speech SDK/speech_llms directory):
        cd <speech_llms directory> && python setup.py install --user

Configuration (create .env in the 4-FruitSorter directory; see .env.example):
    HUAWEI_SIS_AK=your_AccessKey
    HUAWEI_SIS_SK=your_SecretKey
    HUAWEI_SIS_REGION=cn-east-3
    HUAWEI_SIS_PROJECT_ID=your_ProjectID
    DEEPSEEK_API_KEY=your_DeepSeekAPIKey (obtain from https://platform.deepseek.com/)
"""
import os
import json
import subprocess

# Load .env (missing python-dotenv is harmless: system environment variables can be used instead)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ============ Configuration (read uniformly from environment variables) ============
AK = os.getenv("HUAWEI_SIS_AK", "")
SK = os.getenv("HUAWEI_SIS_SK", "")
REGION = os.getenv("HUAWEI_SIS_REGION", "cn-east-3")
PROJECT_ID = os.getenv("HUAWEI_SIS_PROJECT_ID", "")

TTS_VOICE = os.getenv("HUAWEI_TTS_VOICE", "chinese_xiaoyan_common")

# Supported fruits: name -> model class name (consistent with FRUIT_MAP in
# perception/camera_debug.py and class_names in yolo_detector:
# cavocado / lemon / pear / mango / persimmon)
FRUITS_CN2EN = {
    "avocado": "cavocado",
    "lemon": "lemon",
    "pear": "pear",
    "ya pear": "pear",
    "mango": "mango",
    "persimmon": "persimmon",
}



class VoiceAssistant:
    """Voice assistant: listen(), speak(), and parse_intent()."""

    def __init__(self, record_seconds=5):
        self.record_seconds = record_seconds
        self._sr = None
        self._recognizer = None
        self._mic = None
        self._llm = None
        # Whether ASR / TTS credentials are available
        self._sis_ready = bool(AK and SK and PROJECT_ID)
        if not self._sis_ready:
            print("[VOICE] Huawei Cloud AK/SK/PROJECT_ID not configured; ASR/TTS unavailable (configurable in .env)")

        self._init_mic()
        self._init_llm()

    # ---------------- Initialization ----------------
    def _init_mic(self):
        try:
            import speech_recognition as sr
            self._sr = sr
            self._recognizer = sr.Recognizer()
            self._mic = sr.Microphone()
            with self._mic as source:
                print("[VOICE] Calibrating ambient noise...")
                self._recognizer.adjust_for_ambient_noise(source, duration=1)
            print("[VOICE] Microphone initialization complete")
        except Exception as e:
            print(f"[VOICE] Microphone initialization failed (falling back to keyboard input): {e}")
            self._recognizer = None
            self._mic = None

    def _init_llm(self):
        """Initialize LLM (DeepSeek) for intent parsing and dialogue."""
        try:
            from speech.llm_deepseek import DeepSeekLLM
            self._llm = DeepSeekLLM()
            if self._llm.ready:
                print("[VOICE] DeepSeek LLM ready; intent parsing and dialogue available")
            else:
                print("[VOICE] DeepSeek not configured; using local rules for intent parsing (set DEEPSEEK_API_KEY in .env)")
        except Exception as e:
            print(f"[VOICE] Failed to load LLM module, falling back to local rules: {e}")
            self._llm = None

    # ---------------- Listen: Recording + ASR ----------------
    def listen(self):
        """Record an audio clip and return recognized text. Falls back to keyboard input if microphone is unavailable."""
        if self._recognizer is None or self._mic is None:
            try:
                return input("[VOICE] Microphone unavailable, please type command: ").strip()
            except EOFError:
                return ""

        try:
            with self._mic as source:
                print("[VOICE] 🎤 Please speak...")
                audio = self._recognizer.listen(
                    source, timeout=8, phrase_time_limit=self.record_seconds
                )
            audio_data = audio.get_wav_data(convert_rate=16000, convert_width=2)
            wav_path = "voice_command.wav"
            with open(wav_path, "wb") as f:
                f.write(audio_data)
        except self._sr.WaitTimeoutError:
            print("[VOICE] ⏰ Timeout: no speech detected")
            return ""
        except Exception as e:
            print(f"[VOICE] Recording failed: {e}")
            return ""

        return self._asr(wav_path)

    def _asr(self, wav_path):
        """Huawei Cloud short-sentence speech recognition."""
        if not self._sis_ready:
            print("[VOICE] Huawei Cloud credentials not configured; unable to perform speech recognition")
            return ""
        try:
            from huaweicloud_sis.client.asr_client import AsrCustomizationClient
            from huaweicloud_sis.bean.asr_request import AsrCustomShortRequest
            from huaweicloud_sis.bean.sis_config import SisConfig
            from huaweicloud_sis.utils import io_utils

            config = SisConfig()
            config.set_connect_timeout(10)
            config.set_read_timeout(10)
            client = AsrCustomizationClient(AK, SK, REGION, PROJECT_ID, sis_config=config)

            data = io_utils.encode_file(wav_path)
            req = AsrCustomShortRequest("wav", "chinese_16k_general", data)
            req.set_add_punc("no")
            req.set_digit_norm("yes")
            req.set_need_word_info("no")
            result = client.get_short_response(req)

            text = result["result"]["text"].strip()
            print(f"[VOICE] 📝 Recognition result: {text}")
            return text
        except Exception as e:
            print(f"[VOICE] Speech recognition failed: {e}")
            return ""

    # ---------------- Speak: TTS + Playback ----------------
    def speak(self, text):
        """Synthesize text to speech and play it. Prints text only if credentials are missing."""
        if not text:
            return
        print(f"[VOICE] 🔊 Speaking: {text}")
        if not self._sis_ready:
            return
        try:
            from huaweicloud_sis.client.tts_client import TtsCustomizationClient
            from huaweicloud_sis.bean.tts_request import TtsCustomRequest
            from huaweicloud_sis.bean.sis_config import SisConfig

            config = SisConfig()
            config.set_connect_timeout(10)
            config.set_read_timeout(10)
            client = TtsCustomizationClient(AK, SK, REGION, PROJECT_ID, sis_config=config)

            out_path = "voice_reply.wav"
            req = TtsCustomRequest(text)
            req.set_property(TTS_VOICE)
            req.set_audio_format("wav")
            req.set_sample_rate("16000")
            req.set_saved(True)
            req.set_saved_path(out_path)
            client.get_ttsc_response(req)

            self._play(out_path)
        except Exception as e:
            print(f"[VOICE] Speech synthesis failed: {e}")

    @staticmethod
    def _play(path):
        """Cross-platform audio playback: prefers playsound, falls back to aplay (Linux / Orange Pi)."""
        if not os.path.exists(path):
            print(f"[VOICE] Audio file does not exist: {path}")
            return
        try:
            from playsound import playsound
            playsound(path)
            return
        except Exception:
            pass
        try:
            subprocess.run(["aplay", path], check=False)
        except Exception as e:
            print(f"[VOICE] Audio playback failed: {e}")

    # ---------------- Understand: Intent Parsing ----------------
    def parse_intent(self, text):
        """Parse recognized text into {'intent':..., 'fruit':..., 'response':...}."""
        if not text:
            return {"intent": "unknown", "response": "Could not hear clearly, please repeat"}

        if self._llm is not None:
            return self._llm.parse_intent(text)

        return self._parse_rule(text)

    def chat(self, text):
        """Multi-turn dialogue (delegated to DeepSeek LLM)."""
        if self._llm is not None:
            return self._llm.chat(text)
        return "(LLM not configured)"


    @staticmethod
    def _parse_rule(text):
        """Local keyword rule parsing (offline fallback)."""
        t = text.lower()

        if ("camera" in t or "webcam" in t) and ("calib" in t or "calibrate" in t):
            return {"intent": "camera_calib", "response": "Starting camera calibration"}
        if ("arm" in t or "robot" in t) and ("calib" in t or "calibrate" in t):
            return {"intent": "arm_calib", "response": "Starting robotic arm calibration"}
        if "hand-eye" in t or "hand eye" in t or "eyehand" in t or "affine" in t or "matrix" in t:
            return {"intent": "eyehand_calib", "response": "Starting hand-eye calibration"}
        if "quit" in t or "exit" in t or "bye" in t or "goodbye" in t or "close system" in t or "shutdown" in t:
            return {"intent": "quit", "response": "Okay, goodbye"}

        pick_keywords = ["pick", "grab", "grasp", "take", "get", "want", "give me", "fetch"]
        if any(k in t for k in pick_keywords):
            for cn, en in FRUITS_CN2EN.items():
                if cn in t:
                    return {"intent": "pick", "fruit": en, "response": f"Starting to grab {cn}"}

        if "camera" in t or "detect" in t or "scan" in t or "look" in t or "check" in t:
            return {"intent": "detect", "response": "Opening camera to start detection"}

        return {"intent": "unknown", "response": "Sorry, I did not catch that. Please repeat"}


# Simple self-test (no hardware connection; tests intent parsing only)
if __name__ == "__main__":
    assistant = VoiceAssistant()
    samples = [
        "Help me grab a mango",
        "I want a lemon",
        "Camera calibration",
        "Run hand-eye calibration",
        "Open the camera and check",
        "Exit now",
        "How is the weather today",
    ]
    print("\n===== Intent Parsing Self-Test =====")
    for s in samples:
        print(f"  '{s}' -> {assistant.parse_intent(s)}")