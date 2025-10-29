import argparse
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import librosa
import numpy as np
from tqdm.auto import tqdm


TARGET_SAMPLE_RATE = 22_050
DT_SECONDS = 4e-3  # 4 ms step to match SHD preprocessing
HOP_LENGTH = max(1, int(TARGET_SAMPLE_RATE * DT_SECONDS))
N_CHANNELS = 700
SEQUENCE_LENGTH = 250
TEMPO_MIN = 30.0
TEMPO_MAX = 240.0
TEMPO_BIN_WIDTH = 5.0
MAX_SPIKES_PER_FRAME = 10
FRAME_ENERGY_PERCENTILE = 97.5
RANDOM_SEED = 0

# Suppress repetitive mel filter warnings from librosa with low-frequency content.
warnings.filterwarnings(
    "ignore",
    message="Empty filters detected in mel frequency basis.",
    category=UserWarning,
    module="librosa"
)


@dataclass
class SplitBuffers:
    inputs: List[np.ndarray]
    labels: List[int]

    def append(self, spikes: np.ndarray, label: int) -> None:
        self.inputs.append(spikes.astype(np.float32))
        self.labels.append(int(label))

    def export(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.inputs:
            empty_x = np.empty((0, SEQUENCE_LENGTH, N_CHANNELS), dtype=np.float32)
            empty_y = np.empty(0, dtype=np.int64)
            return empty_x, empty_y
        return np.stack(self.inputs), np.array(self.labels, dtype=np.int64)


def tempo_to_class(tempo_bpm: float) -> int:
    tempo_clamped = np.clip(tempo_bpm, TEMPO_MIN, TEMPO_MAX)
    return int(round((tempo_clamped - TEMPO_MIN) / TEMPO_BIN_WIDTH))


def num_tempo_classes() -> int:
    return int((TEMPO_MAX - TEMPO_MIN) / TEMPO_BIN_WIDTH) + 1


def tempo_file_for_audio(audio_path: Path, tempo_root: Path) -> Path:
    genre, index = audio_path.stem.split(".")
    filename = f"gtzan_{genre}_{index}.bpm"
    return tempo_root / filename


def load_tempo_from_file(tempo_path: Path) -> float:
    values = []
    with tempo_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            values.append(float(stripped))

    if not values:
        raise ValueError(f"No tempo values found in {tempo_path}")

    return float(np.mean(values))


def spectrogram_to_spikes(spec: np.ndarray) -> np.ndarray:
    spec_norm = (spec - np.mean(spec)) / (np.std(spec) + 1e-8)
    frames = spec_norm.shape[1]
    spikes = np.zeros((frames, N_CHANNELS), dtype=np.float32)

    for t in range(frames):
        frame = spec_norm[:, t]
        percentile = np.percentile(frame, FRAME_ENERGY_PERCENTILE)
        active = np.argwhere(frame >= percentile).flatten()

        if active.size == 0:
            continue

        if active.size > MAX_SPIKES_PER_FRAME:
            strongest = np.argpartition(frame[active], -MAX_SPIKES_PER_FRAME)[-MAX_SPIKES_PER_FRAME:]
            active = active[strongest]

        mirrored = N_CHANNELS - active - 1
        spikes[t, mirrored] = 1.0

    return spikes


def segment_spikes(spikes: np.ndarray) -> Iterable[np.ndarray]:
    total_frames = spikes.shape[0]

    for start in range(0, total_frames, SEQUENCE_LENGTH):
        window = spikes[start:start + SEQUENCE_LENGTH]
        if window.size == 0:
            continue

        if window.shape[0] < SEQUENCE_LENGTH:
            padding = np.zeros((SEQUENCE_LENGTH - window.shape[0], N_CHANNELS), dtype=np.float32)
            window = np.concatenate((window, padding), axis=0)

        yield window


def process_track(audio_path: Path, tempo_root: Path) -> Tuple[List[np.ndarray], float, str]:
    audio, sr = librosa.load(audio_path.as_posix(), sr=TARGET_SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=N_CHANNELS,
        hop_length=HOP_LENGTH,
        power=2.0,
    )

    spikes = spectrogram_to_spikes(mel)
    segments = list(segment_spikes(spikes))

    tempo_file = tempo_file_for_audio(audio_path, tempo_root)
    tempo_source = "annotation"
    if tempo_file.exists():
        tempo = load_tempo_from_file(tempo_file)
    else:
        tempo_source = "librosa"
        tempo = float(librosa.beat.tempo(y=audio, sr=sr, aggregate=np.median)[0])

    return segments, tempo, tempo_source


def split_tracks(tracks: List[Path], train_ratio: float, val_ratio: float) -> Tuple[List[Path], List[Path], List[Path]]:
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(tracks)

    total = len(tracks)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_split = tracks[:train_end]
    val_split = tracks[train_end:val_end]
    test_split = tracks[val_end:]

    return train_split, val_split, test_split


def save_split(buffer: SplitBuffers, output_dir: Path, split: str) -> None:
    x, y = buffer.export()
    np.save(output_dir / f"{split}X_4ms.npy", x)
    np.save(output_dir / f"{split}Y_4ms.npy", y)


def collect_audio_paths(root: Path) -> List[Path]:
    return sorted(path for path in root.rglob("*.wav"))


def build_dataset(
    audio_root: Path,
    tempo_root: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
) -> None:
    tracks = collect_audio_paths(audio_root)
    if not tracks:
        raise FileNotFoundError(f"No .wav files found under {audio_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    train_tracks, val_tracks, test_tracks = split_tracks(tracks, train_ratio, val_ratio)

    splits = {
        "train": SplitBuffers([], []),
        "val": SplitBuffers([], []),
        "test": SplitBuffers([], []),
    }

    metadata = []

    subsets = [("train", train_tracks), ("val", val_tracks), ("test", test_tracks)]

    for subset_name, subset_tracks in subsets:
        track_iterator = tqdm(
            subset_tracks,
            desc=f"{subset_name.title()} tracks",
            dynamic_ncols=True,
            leave=False,
        )
        for track_path in track_iterator:
            segments, tempo, tempo_source = process_track(track_path, tempo_root)
            label = tempo_to_class(tempo)

            for segment in segments:
                splits[subset_name].append(segment, label)

            metadata.append(
                {
                    "path": track_path.as_posix(),
                    "tempo_bpm": tempo,
                    "tempo_class": label,
                    "num_segments": len(segments),
                    "split": subset_name,
                    "tempo_source": tempo_source,
                }
            )

    for split_name, buffer in splits.items():
        save_split(buffer, output_dir, split_name)

    meta = {
        "tempo_min": TEMPO_MIN,
        "tempo_max": TEMPO_MAX,
        "tempo_bin_width": TEMPO_BIN_WIDTH,
        "n_channels": N_CHANNELS,
        "sequence_length": SEQUENCE_LENGTH,
        "sample_rate": TARGET_SAMPLE_RATE,
        "dt_seconds": DT_SECONDS,
        "hop_length": HOP_LENGTH,
        "max_spikes_per_frame": MAX_SPIKES_PER_FRAME,
        "frame_energy_percentile": FRAME_ENERGY_PERCENTILE,
        "num_tempo_classes": num_tempo_classes(),
        "tempo_root": tempo_root.as_posix(),
        "audio_root": audio_root.as_posix(),
        "tracks": metadata,
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate GTZAN tempo dataset with SHD-style spikes.")
    parser.add_argument("--audio-root", type=Path, required=True, help="Path to the GTZAN audio directory (genres_original).")
    parser.add_argument("--tempo-root", type=Path, required=True, help="Path to the directory containing .bpm annotations.")
    parser.add_argument("--output-dir", type=Path, default=Path("./data"), help="Directory to store processed arrays.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Portion of tracks used for training.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Portion of tracks used for validation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_ratio = args.train_ratio + args.val_ratio
    if total_ratio >= 1.0:
        raise ValueError("Train and validation ratios must sum to less than 1.0 to leave room for a test split.")

    build_dataset(
        audio_root=args.audio_root,
        tempo_root=args.tempo_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )


if __name__ == "__main__":
    main()
