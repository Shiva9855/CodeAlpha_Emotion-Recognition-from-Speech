"""
predict_interactive.py
-------------------------
Interactive terminal version: no command-line arguments needed.
Choose to give a file path, or record live from the microphone.

Usage:
    python predict_interactive.py
"""

import os
from predict import load_artifacts, predict_emotion
import config


def print_result(file_path, result):
    print(f"\nFile: {file_path}")
    print(f"Predicted emotion: {result['predicted_emotion']} (confidence: {result['confidence']*100:.2f}%)")
    print("\nAll class probabilities:")
    for cls, p in sorted(result["all_probabilities"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:10s}: {p*100:5.2f}%")


def get_file_path_from_user():
    while True:
        path = input("\nEnter the path to a .wav file (or 'q' to quit): ").strip().strip('"')
        if path.lower() == "q":
            return None
        if not path.lower().endswith(".wav"):
            print("Please provide a .wav file.")
            continue
        if not os.path.isfile(path):
            print(f"File not found: {path}")
            continue
        return path


def record_from_microphone(duration=4, sr=22050):
    try:
        import sounddevice as sd
        import soundfile as sf
    except (ImportError, OSError) as e:
        print(f"\nMicrophone recording isn't available ({e}).")
        print("Install it with: pip install sounddevice")
        return None

    input(f"\nPress Enter, then speak for {duration} seconds...")
    print("Recording...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("Done recording.")

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(config.OUTPUT_DIR, "mic_recording.wav")
    sf.write(out_path, audio, sr)
    return out_path


def main():
    print("Loading model...")
    model, le, scaler = load_artifacts()
    print("Model loaded. Ready to predict emotions from speech.\n")

    while True:
        print("=" * 50)
        print("What would you like to do?")
        print("  1. Provide the path to an existing .wav file")
        print("  2. Record audio from the microphone")
        print("  3. Quit")
        choice = input("Enter choice (1/2/3): ").strip()

        if choice == "1":
            file_path = get_file_path_from_user()
            if file_path is None:
                continue
        elif choice == "2":
            file_path = record_from_microphone()
            if file_path is None:
                continue
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice, please enter 1, 2, or 3.")
            continue

        try:
            result = predict_emotion(file_path, model, le, scaler)
            print_result(file_path, result)
        except Exception as e:
            print(f"Error while predicting: {e}")


if __name__ == "__main__":
    main()
