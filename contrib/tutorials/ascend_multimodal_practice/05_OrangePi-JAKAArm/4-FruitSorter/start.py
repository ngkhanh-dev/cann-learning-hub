#!/usr/bin/env python3
from tools.eyehand_calib import run_eyehand_calib
from tools.calib_camera_auto import run_camera_calib
from tools.calib_arm import run_arm_calib
from control.gripper_pwm import open_gripper, close_gripper
import csv
import time
import os


def print_voice_help():
    """Print voice command instructions."""
    print("\n" + "="*50)
    print("🍎 Multimodal Robotic Arm Control System")
    print("(Vision + Speech + DeepSeek LLM)")
    print("="*50)
    print("Please speak a command into the microphone, for example:")
    print("  'Camera calibration'   - 9-point camera calibration")
    print("  'Arm calibration'      - 9-point robotic arm calibration")
    print("  'Hand-eye calibration' - Compute hand-eye transformation matrix")
    print("  'Open camera'          - Visual detection and announce current fruits")
    print("  'Grab a mango'         - Voice-commanded grasping of a target fruit")
    print("  'What can you do'      - Chat with DeepSeek (LLM understanding)")
    print("  'Quit'                 - Exit the system")
    print("="*50)
    print("Three control modes:")
    print("  👁️  Vision: YOLO detection → autonomous grasping")
    print("  🎤  Speech: ASR recognition → intent parsing → execution")
    print("  🧠  LLM:    DeepSeek dialogue → complex command understanding")
    print("="*50)


def check_calibration_status():
    """Check calibration status."""
    files_exist = {
        'Camera Calibration': os.path.exists('data/cam_point.csv'),
        'Robotic Arm Calibration': os.path.exists('data/arm_point.csv'),
        'Hand-Eye Calibration': os.path.exists('data/config_relation_matrix.csv')
    }
    
    print("\n📊 Calibration Status:")
    for name, exists in files_exist.items():
        status = "✅ Completed" if exists else "❌ Incomplete"
        print(f"  {name}: {status}")
    
    return all(files_exist.values())


def voice_scan(camera, detector, assistant, duration=6):
    """Voice-triggered detection: scan for a few seconds and announce detected fruits (reusing DetectionCache from camera_debug)."""
    from perception.camera_debug import DetectionCache, FRUIT_MAP_REVERSE

    if camera is None or detector is None:
        assistant.speak("Camera or detector is not initialized")
        return

    cache = DetectionCache()
    start = time.time()
    show = bool(os.environ.get('DISPLAY'))
    while time.time() - start < duration:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        try:
            cache.update(detector.detect(frame))
        except Exception as e:
            print(f"[VOICE] Detection failed: {e}")
        if show:
            try:
                import cv2
                cv2.imshow('Voice Scan', frame)
                cv2.waitKey(1)
            except Exception:
                show = False
    if show:
        try:
            import cv2
            cv2.destroyWindow('Voice Scan')
        except Exception:
            pass

    if cache.ready_fruits:
        names = ", ".join(FRUIT_MAP_REVERSE.get(f, f) for f in cache.ready_fruits)
        assistant.speak(f"Detected {names}. Please say which one to grab")
    else:
        assistant.speak("No fruit detected. Please place fruit in the detection area")


def voice_grab(camera, detector, agent, assistant, target_fruit, timeout=20):
    """Voice-triggered grasping: continuously detect until the target fruit is confirmed, then invoke the existing grasp pipeline."""
    from perception.camera_debug import DetectionCache, FRUIT_MAP_REVERSE

    fruit_cn = FRUIT_MAP_REVERSE.get(target_fruit, target_fruit)

    if agent is None or agent.arm is None:
        assistant.speak("Robotic arm is not initialized and cannot grasp")
        return
    if camera is None or detector is None:
        assistant.speak("Camera or detector is not initialized")
        return

    assistant.speak(f"Looking for {fruit_cn}")
    cache = DetectionCache()
    start = time.time()
    show = bool(os.environ.get('DISPLAY'))
    position = None

    while time.time() - start < timeout:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        try:
            cache.update(detector.detect(frame))
        except Exception as e:
            print(f"[VOICE] Detection failed: {e}")
        if show:
            try:
                import cv2
                cv2.imshow('Voice Grab', frame)
                cv2.waitKey(1)
            except Exception:
                show = False
        if cache.is_ready(target_fruit):
            position = cache.get_position(target_fruit)
            break

    if show:
        try:
            import cv2
            cv2.destroyWindow('Voice Grab')
        except Exception:
            pass

    if not position:
        assistant.speak(f"Could not find {fruit_cn}. Please place it in the detection area and try again")
        return

    assistant.speak(f"Found {fruit_cn}, starting grasp")
    try:
        success = agent.pick_and_place(position, target_fruit)
        if success:
            agent.reset_arm()
            assistant.speak(f"Finished grasping {fruit_cn}")
        else:
            assistant.speak(f"Failed to grasp {fruit_cn}")
    except Exception as e:
        print(f"[ERROR] Error during grasping: {e}")
        import traceback
        traceback.print_exc()
        assistant.speak("An error occurred during grasping")


def main():
    print("[SYSTEM] System starting...")
    
    # Check calibration status
    all_calibrated = check_calibration_status()
    if not all_calibrated:
        print("\n⚠️  Some calibrations are incomplete. Please complete calibration before grasping.")

    # Hardware initialization
    arm = None
    try:
        from control.gripper_pwm import init_gripper
        from control.jaka_arm import JakaArm
        
        print("[SYSTEM] Initializing gripper...")
        init_gripper()
        
        print("[SYSTEM] Initializing robotic arm...")
        arm = JakaArm()
            
    except Exception as e:
        print(f"[ERROR] Hardware initialization failed: {e}")
        print("[WARN] Running in arm-free mode")

    # Perception module
    camera = None
    detector = None
    try:
        from perception.camera import Camera
        from perception.yolo_detector import YoloDetector
        
        print("[SYSTEM] Initializing camera...")
        camera = Camera()
        
        print("[SYSTEM] Initializing YOLO detector...")
        detector = YoloDetector()
        
    except Exception as e:
        print(f"[ERROR] Perception module initialization failed: {e}")

    # Task agent
    agent = None
    if camera and detector:
        try:
            from agent.task_agent import TaskAgent
            print("[SYSTEM] Initializing task agent...")
            agent = TaskAgent(
                camera=camera,
                detector=detector,
                arm=arm,
                gripper=None
            )
        except Exception as e:
            print(f"[ERROR] Task agent initialization failed: {e}")

    # Voice assistant initialization (speech features encapsulated in speech/huawei_voice.py)
    assistant = None
    try:
        from speech.huawei_voice import VoiceAssistant
        print("[SYSTEM] Initializing voice assistant...")
        assistant = VoiceAssistant()
    except Exception as e:
        print(f"[ERROR] Voice assistant initialization failed: {e}")

    if assistant is None:
        print("[ERROR] Voice assistant unavailable, exiting system")
        return

    print("\n[SYSTEM] System ready!")
    print_voice_help()
    assistant.speak("Fruit sorting system is ready. Please speak a command")

    # Main loop (voice control)
    while True:
        try:
            text = assistant.listen()
            if not text:
                continue

            intent_data = assistant.parse_intent(text)
            intent = intent_data.get('intent', 'unknown')
            response = intent_data.get('response', '')
            if response:
                assistant.speak(response)

            if intent == 'camera_calib':
                print("\n[SYSTEM] Starting camera calibration...")
                if camera:
                    camera.release()
                    time.sleep(1)
                try:
                    run_camera_calib()
                except Exception as e:
                    print(f"[ERROR] Camera calibration failed: {e}")
                # Re-initialize camera
                if camera:
                    try:
                        from perception.camera import Camera
                        camera = Camera()
                    except Exception:
                        pass

            elif intent == 'arm_calib':
                print("\n[SYSTEM] Starting robotic arm calibration...")
                if arm:
                    try:
                        run_arm_calib(arm)
                    except Exception as e:
                        print(f"[ERROR] Robotic arm calibration failed: {e}")
                else:
                    print("[ERROR] Robotic arm is not initialized")
                    assistant.speak("Robotic arm is not initialized")

            elif intent == 'eyehand_calib':
                print("\n[SYSTEM] Starting hand-eye calibration...")
                if not os.path.exists('data/cam_point.csv'):
                    print("[ERROR] Please complete camera calibration first!")
                    assistant.speak("Please complete camera calibration first")
                elif not os.path.exists('data/arm_point.csv'):
                    print("[ERROR] Please complete robotic arm calibration first!")
                    assistant.speak("Please complete robotic arm calibration first")
                else:
                    try:
                        run_eyehand_calib()
                        print("[SYSTEM] Hand-eye calibration completed!")
                        assistant.speak("Hand-eye calibration completed")
                    except Exception as e:
                        print(f"[ERROR] Hand-eye calibration failed: {e}")

            elif intent == 'detect':
                print("\n[SYSTEM] Opening camera for detection...")
                voice_scan(camera, detector, assistant)

            elif intent == 'pick':
                fruit = intent_data.get('fruit')
                if fruit:
                    voice_grab(camera, detector, agent, assistant, fruit)
                else:
                    assistant.speak("Please specify which fruit to grab")

            elif intent == 'chat':
                # 🧠 LLM multi-turn dialogue mode: DeepSeek understands and replies
                reply = assistant.chat(text)
                print(f"[LLM] 🤖 {reply}")
                assistant.speak(reply)

            elif intent == 'status':
                # Query system status
                status_parts = []
                status_parts.append(f"Robotic arm: {'Connected' if arm else 'Disconnected'}")
                status_parts.append(f"Camera: {'OK' if camera else 'Not initialized'}")
                status_parts.append(f"Detector: {'Ready' if detector else 'Not initialized'}")
                all_calib = check_calibration_status()
                status_parts.append(f"Calibration: {'All completed' if all_calib else 'Incomplete'}")
                status_text = ", ".join(status_parts)
                print(f"[STATUS] {status_text}")
                assistant.speak(status_text)

            elif intent == 'quit':
                print("\n[SYSTEM] Exiting system")
                assistant.speak("Exiting system, goodbye")
                break

            else:
                # Unrecognized commands are forwarded to LLM chat (let the LLM attempt understanding)
                print(f"[SYSTEM] No preset intent matched, forwarding to DeepSeek chat: {text}")
                reply = assistant.chat(text)
                print(f"[LLM] 🤖 {reply}")
                assistant.speak(reply)

        except KeyboardInterrupt:
            print("\n[SYSTEM] User exited program")
            break
        except Exception as e:
            print(f"[ERROR] Execution error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)


if __name__ == "__main__":
    main()