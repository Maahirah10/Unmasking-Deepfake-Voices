import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

def save_spectrogram(wav_path, output_path):
    y, sr = librosa.load(wav_path)
    ms = librosa.feature.melspectrogram(y=y, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)

    plt.figure(figsize=(2.24, 2.24), dpi=100)
    librosa.display.specshow(log_ms, sr=sr)
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def convert_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for label in ['real', 'fake']:
        in_dir = os.path.join(input_folder, label)
        out_dir = os.path.join(output_folder, label)
        os.makedirs(out_dir, exist_ok=True)
        for filename in os.listdir(in_dir):
            if filename.endswith('.wav'):
                wav_path = os.path.join(in_dir, filename)
                out_path = os.path.join(out_dir, filename.replace('.wav', '.png'))
                save_spectrogram(wav_path, out_path)
                print(f"✅ Saved: {out_path}")

# ✅ Run the script
convert_folder("wav_data", "data")
