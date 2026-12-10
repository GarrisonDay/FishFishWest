
import pyautogui
import time

print("Starting mouse test in 3 seconds...")
time.sleep(3)

for i in range(5):
    x = 500 + (i * 150)
    y = 400 + (i * 100)

    pyautogui.moveTo(x, y, duration=0.2)

    print(f"Requested: ({x}, {y})")
    print(f"Actual: {pyautogui.position()}")

    time.sleep(1)

print("Test finished.")
