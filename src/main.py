"""Run the fishing audio detector and fish-circle tracker together."""

import threading

from cast_n_pull import cast_n_pull
from track_fish_icon import main as track_fish_icon


def run_worker(name, function, stop_event):
    """Run one part of the auto fisher and stop both parts if it fails."""

    try:
        function(stop_event)
    except Exception as error:
        print(f"\\n{name} stopped because of an error: {error}")
        stop_event.set()


def main():
    stop_event = threading.Event()

    print("Starting auto fisher...")
    print("Audio detection will click when a bite is heard.")
    print("Fish tracking will move the mouse to the circle center.")
    print("Press Ctrl+C to stop both parts.\\n")

    audio_thread = threading.Thread(
        target=run_worker,
        args=("Audio detector", cast_n_pull, stop_event),
        name="audio-detector",
    )

    tracking_thread = threading.Thread(
        target=run_worker,
        args=("Fish tracker", track_fish_icon, stop_event),
        name="fish-tracker",
    )

    audio_thread.start()
    tracking_thread.start()

    try:
        while audio_thread.is_alive() or tracking_thread.is_alive():
            audio_thread.join(timeout=0.2)
            tracking_thread.join(timeout=0.2)
    except KeyboardInterrupt:
        print("\\nStopping auto fisher...")
        stop_event.set()
        audio_thread.join()
        tracking_thread.join()

    print("Auto fisher stopped.")


if __name__ == "__main__":
    main()
