
import cv2
import mss
import numpy as np
import time
from pathlib import Path

IMAGE_FOLDER = Path(__file__).resolve().parent.parent / "data" / "images"
MATCH_THRESHOLD = 0.70
CHECK_INTERVAL = 0.1

def capture_screen(sct):
    #set to main monitor
    screenshot = sct.grab(sct.monitors[1])
    screen = np.array(screenshot)
    screen = cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR)
    return screen

def load_fish_templates():
    """Load fish images and crop transparent backgrounds."""

    templates = {}

    for image_path in IMAGE_FOLDER.glob("*.png"):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            print(f"Could not load {image_path.name}")
            continue

        if image.ndim == 3 and image.shape[2] == 4:

            alpha = image[:, :, 3]

            # Ignore nearly transparent pixels
            mask = np.where(alpha > 128, 255, 0).astype(np.uint8)

            points = cv2.findNonZero(mask)

            if points is None:
                print(f"No visible fish in {image_path.name}")
                continue

            # Find the fish boundaries
            x, y, width, height = cv2.boundingRect(points)

            # Crop the fish
            cropped_image = image[y:y + height, x:x + width]

            template = cv2.cvtColor(
                cropped_image[:, :, :3],
                cv2.COLOR_BGR2GRAY
            )

            mask = cropped_image[:, :, 3]
            mask = np.where(mask > 128, 255, 0).astype(np.uint8)

        else:

            template = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            mask = None

        templates[image_path.name] = (template, mask)

        print(
            f"Loaded {image_path.name}: "
            f"{template.shape[1]}x{template.shape[0]}"
        )

    return templates



def detect_fish(screen, fish_templates):
    """Find the strongest fish match across all templates."""

    screen_gray = cv2.cvtColor(
        screen,
        cv2.COLOR_BGR2GRAY
    )

    best_match = None
    best_score = -1
    best_image = None

    screen_height, screen_width = screen_gray.shape

    for name, (template, mask) in fish_templates.items():

        fish_height, fish_width = template.shape[:2]

        # Skip templates larger than the screen
        if fish_height > screen_height or fish_width > screen_width:
            continue

        # Use masked matching for transparent PNGs
        if mask is not None and np.count_nonzero(mask) > 0:

            result = cv2.matchTemplate(
                screen_gray,
                template,
                cv2.TM_CCORR_NORMED,
            )

        else:

            result = cv2.matchTemplate(
                screen_gray,
                template,
                cv2.TM_CCOEFF_NORMED
            )

        # Find the strongest match for this image
        _, match_value, _, max_loc = cv2.minMaxLoc(result)

        if match_value > best_score:

            best_score = match_value
            best_image = name

            fish_x = max_loc[0] + fish_width // 2
            fish_y = max_loc[1] + fish_height // 2

            best_match = (fish_x, fish_y)

    # Only accept sufficiently strong matches
    if best_score < MATCH_THRESHOLD:
        return None, best_score, best_image

    return best_match, best_score, best_image


def main():

    fish_templates = load_fish_templates()

    if not fish_templates:
        print("No fish images found!")
        print(f"Check folder: {IMAGE_FOLDER}")
        return

    print(f"\nLoaded {len(fish_templates)} fish images.")
    print("Starting detection...\n")

    start_time = time.time()
    highest_match = 0

    with mss.MSS() as sct:

        while True:

            screen = capture_screen(sct)

            match, match_value, best_image = detect_fish(
                screen,
                fish_templates
            )

            # Track highest score during the five-second interval
            highest_match = max(highest_match, match_value)

            # Print the current result
            if match is None:

                print(
                    f"Fish not detected | "
                    f"Current score: {match_value:.3f} | "
                    f"Best image: {best_image}"
                )

            else:

                fish_x, fish_y = match

                print(
                    f"Fish detected! "
                    f"Position: ({fish_x}, {fish_y}) | "
                    f"Score: {match_value:.3f} | "
                    f"Image: {best_image}"
                )

            # Report the highest score every five seconds
            if time.time() - start_time >= 5:

                print(
                    f"\nHighest score in last 5 seconds: "
                    f"{highest_match:.3f}\n"
                )

                highest_match = 0
                start_time = time.time()

            time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nStopped fish detection.")
