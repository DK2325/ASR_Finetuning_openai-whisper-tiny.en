import json
import soundfile as sf
from tqdm import tqdm

def clean_manifest(manifest_path, output_path):
    print(f"Scanning {manifest_path} for corrupted audio files...")
    
    valid_entries = []
    corrupted_count = 0
    total_count = 0
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in tqdm(lines, desc="Checking files"):
        entry = json.loads(line)
        total_count += 1
        try:
            # Check if the audio file is readable
            _ = sf.info(entry["audio_filepath"])
            valid_entries.append(entry)
        except Exception:
            corrupted_count += 1
            
    print(f"Finished scanning {manifest_path}!")
    print(f"Total files: {total_count}")
    print(f"Corrupted files removed: {corrupted_count}")
    print(f"Valid files remaining: {len(valid_entries)}")
    
    # Save the verified clean manifest
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in valid_entries:
            f.write(json.dumps(entry) + '\n')
    print(f"Cleaned manifest saved to {output_path}\n")

if __name__ == "__main__":
    clean_manifest("train_manifest.json", "train_manifest_clean.json")
    clean_manifest("val_manifest.json", "val_manifest_clean.json")
