import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import tools

import sys
sys.path.append("../..")
import snn


def build_model(input_size: int, hidden_size: int, num_classes: int, label_last: bool) -> torch.nn.Module:
    model = snn.models.SimpleResRNN(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=num_classes,
        adaptive_omega_a=10.0,
        adaptive_omega_b=90.0,
        adaptive_b_offset_a=0.1,
        adaptive_b_offset_b=1.0,
        out_adaptive_tau_mem_mean=20.0,
        out_adaptive_tau_mem_std=5.0,
        label_last=label_last,
        mask_prob=0.0,
        output_bias=False,
    )
    return torch.jit.script(model)


def evaluate(
        checkpoint: Path,
        dataset_dir: Path,
        batch_size: int,
        device: torch.device,
) -> None:
    metadata = tools.load_metadata(dataset_dir)
    sequence_length = metadata["sequence_length"]
    input_size = metadata["n_channels"]
    num_classes = metadata["num_tempo_classes"]

    test_dataset = tools.load_split(dataset_dir, "test")
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    label_last = True

    model = build_model(input_size, hidden_size=256, num_classes=num_classes, label_last=label_last).to(device)
    checkpoint_data = torch.load(checkpoint.as_posix(), map_location=device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    criterion = torch.nn.NLLLoss()

    total_loss = 0.0
    total_correct = 0
    total_spikes = 0.0
    total_samples = len(test_dataset)

    with torch.no_grad():
        for inputs, targets in test_loader:
            input_seq = inputs.permute(1, 0, 2).to(device)
            target = targets.to(device)

            outputs, _, sop = model(input_seq)
            loss = tools.apply_seq_loss(criterion=criterion, outputs=outputs, target=target)

            total_loss += loss.item()
            total_correct += tools.count_correct_predictions(outputs.mean(dim=0), target)
            total_spikes += sop.item()

    avg_loss = total_loss / len(test_loader)
    accuracy = (total_correct / total_samples) * 100.0
    avg_spikes = total_spikes / total_samples

    print(f"Checkpoint: {checkpoint.name}")
    print(f"Test loss: {avg_loss:.4f}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Average spikes per sample: {avg_spikes:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BRF tempo detection models on GTZAN spikes.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the saved model checkpoint (.pt).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("./data"), help="Directory with processed GTZAN data.")
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate(args.checkpoint, args.dataset_dir, args.batch_size, device)


if __name__ == "__main__":
    main()
