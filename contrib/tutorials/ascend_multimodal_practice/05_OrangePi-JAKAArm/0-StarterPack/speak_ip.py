import os
import socket
import time
import pygame
from datetime import datetime

LOG_PATH = "./speak_ip.log"
VOICE_DIR = "./voice"

def log(msg, max_lines=50):
    now = f"[{datetime.now()}] {msg}\n"
    try:
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r") as f:
                lines = f.readlines()[-(max_lines - 1):]
        else:
            lines = []
        lines.append(now)
        with open(LOG_PATH, "w") as f:
            f.writelines(lines)
    except Exception as e:
        print(f"Failed to write log: {e}")

def wait_for_audio_device(timeout=25):
    log("🕒 Waiting for audio device initialization...")
    start = time.time()
    attempt = 1
    while time.time() - start < timeout:
        try:
            log(f"🧪 Attempt {attempt} to initialize pygame.mixer")
            pygame.mixer.init()
            pygame.mixer.quit()
            log("✅ Audio device ready")
            return True
        except Exception as e:
            log(f"❌ Attempt failed: {e}")
            time.sleep(1)
            attempt += 1
    log("❌ Timed out waiting for audio device; aborting announcement")
    return False

def get_local_ip(retries=5, delay=3):
    for attempt in range(retries):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("114.114.114.114", 0))
            ip = s.getsockname()[0]
        except Exception:
            ip = "127.0.0.1"
        finally:
            s.close()
        if ip != "127.0.0.1":
            return ip
        log(f"⚠️ Attempt {attempt+1}/{retries} to obtain IP failed; retrying shortly...")
        time.sleep(delay)
    log("❌ Failed to obtain a valid IP after all retries; using 127.0.0.1")
    return "127.0.0.1"

def play_sound(name):
    path = os.path.join(VOICE_DIR, f"{name}.mp3")
    log(f"🔊 Attempting to play: {path}")
    if not os.path.exists(path):
        log(f"❌ Voice file not found: {path}")
        return
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(0.9)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        pygame.mixer.quit()
    except Exception as e:
        log(f"❌ Playback failed: {e}")

if __name__ == '__main__':
    try:
        log("🚀 Script started")

        # os.environ["SDL_AUDIODRIVER"] = "alsa"
        os.environ["AUDIODEV"] = "hw:0,0"

        if not wait_for_audio_device():
            exit(1)

        ip = get_local_ip()
        log(f"📡 Obtained IP: {ip}")

        # Audio filenames in VOICE_DIR use Unicode escapes to match the original MP3 assets
        if os.path.exists(os.path.join(VOICE_DIR, "\u542f\u52a8\u6210\u529f.mp3")):  # startup_success.mp3
            play_sound("\u542f\u52a8\u6210\u529f")

        if ip == "127.0.0.1":
            if os.path.exists(os.path.join(VOICE_DIR, "\u7f51\u7edc\u5f02\u5e38.mp3")):  # network_error.mp3
                play_sound("\u7f51\u7edc\u5f02\u5e38")
            log("⚠️ Invalid IP; announced network error")
        else:
            play_sound("IP\u5730\u5740\u4e3a")  # ip_address_is.mp3
            for ch in ip:
                if ch == ".":
                    play_sound("\u70b9")  # dot.mp3
                elif ch.isdigit():
                    play_sound(ch)

        log("✅ Announcement complete")

    except Exception as e:
        log(f"🔥 Top-level script error: {e}")
