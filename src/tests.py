from pathlib import Path
from scipy.io import wavfile
from cast_n_pull import *

print("what option?")
print("1: audio shape")
print("2: audio devices")
option = input()
SOUND_FOLDER = Path(__file__).resolve().parent.parent / "data" / "sounds"

if option == "1":
    sound_files = list(SOUND_FOLDER.glob("*.wav"))

    print(f"Found {len(sound_files)} sound files.")

    for filename in sound_files:
        sample_rate, audio = wavfile.read(filename)

        print(f"\nFile: {filename.name}")
        print(f"Sample rate: {sample_rate}")
        print(f"Audio shape: {audio.shape}")
elif option == "2":
    print("Audio devices:")