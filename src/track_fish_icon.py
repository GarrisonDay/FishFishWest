"""Find the fishing minigame circle anywhere on the screen and follow its center."""

import time

import cv2
import mss
import numpy as np
import pyautogui


# These values scale with the screen height, so they work at 1280x720,
# 1920x1080, and other common resolutions.
MIN_RADIUS_RATIO = 0.045
MAX_RADIUS_RATIO = 0.18
MIN_DISTANCE_RATIO = 0.10
CHECK_INTERVAL = 0.04


def capture_screen(sct):
    """Capture the primary monitor and return its screen coordinates."""

    monitor = sct.monitors[1]
    screenshot = np.array(sct.grab(monitor))
    screen = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

    return screen, monitor["left"], monitor["top"]


def score_circle(gray, circle):
    """Score a circle using its bright outer ring and white fish inside."""

    x, y, radius = circle
    height, width = gray.shape

    # Sample points around the ring. The game's circle has a bright outline.
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring_values = []

    for angle in angles:
        px = int(round(x + np.cos(angle) * radius))
        py = int(round(y + np.sin(angle) * radius))

        if 0 <= px < width and 0 <= py < height:
            ring_values.append(gray[py, px])

    if not ring_values:
        return 0.0

    ring_score = np.mean(np.array(ring_values) > 145)

    # The fish itself is bright and normally appears inside the circle.
    inner_radius = int(radius * 0.55)
    x1 = max(0, x - inner_radius)
    x2 = min(width, x + inner_radius + 1)
    y1 = max(0, y - inner_radius)
    y2 = min(height, y + inner_radius + 1)

    yy, xx = np.ogrid[y1:y2, x1:x2]
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= inner_radius ** 2
    inner = gray[y1:y2, x1:x2]
    white_inside = np.count_nonzero((inner > 190) & inside)
    inside_area = max(1, np.count_nonzero(inside))
    fish_score = min(1.0, white_inside / (inside_area * 0.025))

    # Favor a clear bright ring and a bright fish in its center.
    return float(ring_score * 0.65 + fish_score * 0.35)


def find_circle_center(screen):
    """Find the best circular fishing indicator anywhere on the screen."""

    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    height, width = gray.shape
    min_radius = max(20, int(height * MIN_RADIUS_RATIO))
    max_radius = int(height * MAX_RADIUS_RATIO)
    min_distance = max(40, int(height * MIN_DISTANCE_RATIO))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_distance,
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None, 0.0

    circles = np.round(circles[0]).astype(int)
    best_circle = None
    best_score = 0.0

    for circle in circles:
        score = score_circle(gray, circle)

        if score > best_score:
            best_score = score
            best_circle = circle

    # A real fishing indicator has a bright circular border and fish inside.
    if best_circle is None or best_score < 0.30:
        return None, best_score

    return (int(best_circle[0]), int(best_circle[1])), best_score


def main(stop_event=None):
    print("Starting fish-circle tracking...")
    print("Searching the entire screen, including the top-left corner.")
    print("Press Ctrl+C to stop.\n")

    pyautogui.PAUSE = 0

    with mss.MSS() as sct:
        while stop_event is None or not stop_event.is_set():
            frame_start = time.perf_counter()

            screen, monitor_left, monitor_top = capture_screen(sct)
            center, score = find_circle_center(screen)

            if center is not None:
                target_x = monitor_left + center[0]
                target_y = monitor_top + center[1]

                # Move to the center of the circle, not to the fish artwork.
                pyautogui.moveTo(target_x, target_y, duration=0)

                print(
                    f"Circle: ({target_x}, {target_y}) | "
                    f"Mouse: {pyautogui.position()} | Score: {score:.3f}"
                )
            else:
                print(f"Fishing circle not found | Best score: {score:.3f}")

            remaining = CHECK_INTERVAL - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped fish tracking.")
