# control/gripper_pwm.py
import wiringpi
import time

GRIPPER_PIN = 19
DUTY_OPEN = 21    # Open gripper (reference code value)
DUTY_CLOSE = 27   # Close gripper (reference code value)

_wiringpi_initialized = False

def _setup_pwm():
    """Configure PWM before each operation (following 5.move_with_gripper.py)."""
    global _wiringpi_initialized
    if not _wiringpi_initialized:
        wiringpi.wiringPiSetup()
        _wiringpi_initialized = True
    
    wiringpi.pinMode(GRIPPER_PIN, 1)
    # Initialize to DUTY_OPEN (21) so the gripper opens on startup without over-extending
    wiringpi.softPwmCreate(GRIPPER_PIN, DUTY_OPEN, 100)

def init_gripper():
    """Initialize gripper."""
    try:
        _setup_pwm()
        print(f"[GRIPPER] Initialization succeeded")
    except Exception as e:
        print(f"[GRIPPER] Initialization failed: {e}")

def open_gripper():
    """Open gripper."""
    print(f"[GRIPPER] Opening gripper (PWM={DUTY_OPEN})")
    try:
        _setup_pwm()
        wiringpi.softPwmWrite(GRIPPER_PIN, DUTY_OPEN)
        return True
    except Exception as e:
        print(f"[GRIPPER] Open failed: {e}")
        return False

def close_gripper():
    """Close gripper."""
    print(f"[GRIPPER] Closing gripper (PWM={DUTY_CLOSE})")
    try:
        _setup_pwm()
        wiringpi.softPwmWrite(GRIPPER_PIN, DUTY_CLOSE)
        return True
    except Exception as e:
        print(f"[GRIPPER] Close failed: {e}")
        return False

def test_gripper():
    """Test gripper."""
    print("Testing gripper...")
    
    print("1. Opening gripper")
    open_gripper()
    time.sleep(1)
    
    print("2. Closing gripper")
    close_gripper()
    time.sleep(1)
    
    print("3. Opening again")
    open_gripper()
    
    print("Test completed")

if __name__ == "__main__":
    test_gripper()