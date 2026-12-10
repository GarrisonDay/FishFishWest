
import cv2
import mss
import numpy as np
import time
from pathlib import Path


# Folder containing fish images
IMAGE_FOLDER = Path(__file__).resolve().parent.parent / "data" / "images"

# Minimum similarity score
MATCH_THRESHOLD = 0.90

# How often to check the screen
CHECK_INTERVAL = 0.1


def capture_screen(sct):
    """Capture the primary monitor."""

    screenshot = sct.grab(sct.monitors[1])

    screen = np.array(screenshot)
    screen = cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR)

    return screen


def load_fish_templates():
    """Load fish images and create masks using their black backgrounds."""

    templates = {}

    for image_path in IMAGE_FOLDER.glob("*.png"):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            print(f"Could not load {image_path.name}")
            continue

        # Convert image to grayscale
        gray = cv2.cvtColor(
            image[:, :, :3],
            cv2.COLOR_BGR2GRAY
        )

        # Create a mask that ignores the black background
        mask = np.where(
            gray > 200,
            255,
            0
        ).astype(np.uint8)

        # Find the fish boundaries
        points = cv2.findNonZero(mask)

        if points is None:
            print(f"No fish found in {image_path.name}")
            continue

        # Crop around the fish
        x, y, width, height = cv2.boundingRect(points)

        template = gray[y:y + height, x:x + width]
        mask = mask[y:y + height, x:x + width]

        templates[image_path.name] = (template, mask)

        print(
            f"Loaded {image_path.name}: "
            f"{image.shape[1]}x{image.shape[0]} "
            f"-> {template.shape[1]}x{template.shape[0]}"
        )

    return templates


def detect_fish(screen, fish_templates):
    """Find the strongest fish match across all templates."""

    screen_gray = cv2.cvtColor(
        screen,
        cv2.COLOR_BGR2GRAY
    )

    best_match = None
    best_score = 0
    best_image = None

    screen_height, screen_width = screen_gray.shape

    for name, (template, mask) in fish_templates.items():

        fish_height, fish_width = template.shape[:2]

        # Skip templates larger than the screen
        if fish_height > screen_height or fish_width > screen_width:
            continue

        # Match the fish while ignoring the black background
        result = cv2.matchTemplate(
            screen_gray,
            template,
            cv2.TM_SQDIFF_NORMED,
            mask=mask
        )

        # Find the smallest difference
        min_value, _, min_loc, _ = cv2.minMaxLoc(result)

        # Convert difference into a similarity score
        score = float(np.clip(1.0 - min_value, 0.0, 1.0))

        if score > best_score:

            best_score = score
            best_image = name

            fish_x = min_loc[0] + fish_width // 2
            fish_y = min_loc[1] + fish_height // 2

            best_match = (fish_x, fish_y)

    # Reject weak matches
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

            highest_match = max(highest_match, match_value)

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

            # Report highest score every five seconds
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
