from pathlib import Path
import time
from math import gcd

import numpy as np
import pyautogui
import pyaudiowpatch as pyaudio
from scipy.io import wavfile
from scipy.signal import correlate, resample_poly


# Folder containing the trimmed bite recordings
SOUND_FOLDER = Path(__file__).resolve().parent.parent / "data" / "sounds"

SAMPLE_RATE = 44100

THRESHOLD = 0.5
CLICK_COOLDOWN = 1.0


def load_sounds():
    bite_sounds = {}

    for i in range(1, 6):
        filename = SOUND_FOLDER / f"saloon{i}{i}.wav"

        sample_rate, audio = wavfile.read(filename)

        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"{filename.name} must be 44,100 Hz")

        # Convert stereo to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        # Convert to floating-point numbers
        audio = audio.astype(np.float32)

        # Normalize
        audio /= np.max(np.abs(audio)) + 1e-10

        bite_sounds[filename.name] = audio

    return bite_sounds


def compare_audio(live_audio, bite_sounds):
    scores = {}

    for name, target in bite_sounds.items():

        if len(target) > len(live_audio):
            continue

        # Compare the recording against the live audio
        similarity = correlate(
            live_audio,
            target,
            mode="valid",
            method="fft"
        )

        # Calculate energy in each matching section
        energy = correlate(
            live_audio ** 2,
            np.ones(len(target), dtype=np.float32),
            mode="valid",
            method="fft"
        )

        energy = np.maximum(energy, 0)

        target_energy = np.sum(target ** 2)

        # Normalize the comparison score
        normalized = np.abs(similarity) / (
            np.sqrt(energy * target_energy) + 1e-10
        )

        scores[name] = float(np.max(normalized))

    return scores


def cast_n_pull(stop_event=None):
    bite_sounds = load_sounds()

    print(f"Loaded {len(bite_sounds)} bite recordings.")

    # Find the computer's default system audio
    audio = pyaudio.PyAudio()
    stream = None

    try:
        loopback = audio.get_default_wasapi_loopback()

        LIVE_SAMPLE_RATE = int(loopback["defaultSampleRate"])
        CHANNELS = loopback["maxInputChannels"]

        CHUNK_SIZE = LIVE_SAMPLE_RATE // 10

        RESAMPLED_CHUNK_SIZE = (
            CHUNK_SIZE * SAMPLE_RATE // LIVE_SAMPLE_RATE
        )

        print("Using default system audio:", loopback["name"])
        print("Sample rate:", LIVE_SAMPLE_RATE)
        print("Channels:", CHANNELS)
        print("Listening for bite sounds...")

        longest_sound = max(
            len(sound) for sound in bite_sounds.values()
        )

        buffer_size = longest_sound + RESAMPLED_CHUNK_SIZE

        live_buffer = np.zeros(buffer_size, dtype=np.float32)

        last_click_time = 0
        highest_score = 0
        start_time = time.time()

        # Open the system audio stream
        stream = audio.open(
            format=pyaudio.paFloat32,
            channels=CHANNELS,
            rate=LIVE_SAMPLE_RATE,
            input=True,
            input_device_index=loopback["index"],
            frames_per_buffer=CHUNK_SIZE
        )

        while stop_event is None or not stop_event.is_set():

            # Capture the next 0.1 seconds of game audio
            data = stream.read(
                CHUNK_SIZE,
                exception_on_overflow=False
            )

            samples = np.frombuffer(data, dtype=np.float32)

            # Convert live audio to mono
            if CHANNELS > 1:
                samples = samples.reshape(-1, CHANNELS).mean(axis=1)

            # Convert live audio to 44,100 Hz
            common = gcd(LIVE_SAMPLE_RATE, SAMPLE_RATE)

            samples = resample_poly(
                samples,
                SAMPLE_RATE // common,
                LIVE_SAMPLE_RATE // common
            ).astype(np.float32)

            # Move old audio out and add new audio
            live_buffer = np.roll(
                live_buffer,
                -len(samples)
            )

            live_buffer[-len(samples):] = samples

            # Compare live audio with all five bite recordings
            scores = compare_audio(live_buffer, bite_sounds)

            if not scores:
                continue

            best_match = max(scores, key=scores.get)
            best_score = scores[best_match]

            # Store the highest score for reporting
            highest_score = max(highest_score, best_score)

            # Detect a bite and click
            if (
                best_score > THRESHOLD
                and time.time() - last_click_time >= CLICK_COOLDOWN
            ):
                print(f"\nBITE DETECTED! {best_match}: {best_score:.3f}")
                pyautogui.click(button="left")
                last_click_time = time.time()

            # Print the highest similarity every 5 seconds
            if time.time() - start_time >= 5:
                print(
                    f"Highest similarity in last 5 seconds: "
                    f"{highest_score:.3f}"
                )

                highest_score = 0
                start_time = time.time()

    except KeyboardInterrupt:
        print("\nStopped listening.")

    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()

        audio.terminate()


if __name__ == "__main__":
    cast_n_pull()
