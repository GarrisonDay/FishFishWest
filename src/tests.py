
import pyaudiowpatch as pyaudio
import time

audio = pyaudio.PyAudio()

try:
    device = audio.get_device_info_by_index(27)

    print("Device information:")
    print(device)

    print("\nTrying to open device 27...")

    stream = audio.open(
        format=pyaudio.paInt16,
        channels=2,
        rate=48000,
        input=True,
        input_device_index=27,
        frames_per_buffer=1024
    )

    print("SUCCESS! Recording system audio for 5 seconds.")

    for i in range(5):
        stream.read(1024, exception_on_overflow=False)
        print("Recording...")

    stream.stop_stream()
    stream.close()

except Exception as error:
    print("FAILED:", error)

finally:
    audio.terminate()
