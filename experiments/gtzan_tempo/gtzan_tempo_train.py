import random
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

import tools

import sys

repo_root = Path(__file__).resolve().parents[2]
sys.path.append((repo_root / "brf-neurons").as_posix())

import snn


################################################################
# General settings
################################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    pin_memory = True
    num_workers = 1
else:
    pin_memory = False
    num_workers = 0

print(device)

################################################################
# Dataset loading
################################################################

dataset_dir = Path("./data")
metadata = tools.load_metadata(dataset_dir)

sequence_length = metadata["sequence_length"]
input_size = metadata["n_channels"]
num_classes = metadata["num_tempo_classes"]

train_dataset = tools.load_split(dataset_dir, "train")
val_dataset = tools.load_split(dataset_dir, "val")
test_dataset = tools.load_split(dataset_dir, "test")

train_dataset_size = len(train_dataset)
val_dataset_size = len(val_dataset)
test_dataset_size = len(test_dataset)

batch_size = 64
val_batch_size = 128
test_batch_size = 128

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    pin_memory=pin_memory,
    shuffle=True,
    drop_last=False,
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=val_batch_size,
    num_workers=num_workers,
    pin_memory=pin_memory,
    shuffle=False,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=test_batch_size,
    num_workers=num_workers,
    pin_memory=pin_memory,
    shuffle=False,
    drop_last=False,
)

################################################################
# Model configuration
################################################################

hidden_size = 256
label_last = True
sub_seq_length = 0

criterion = torch.nn.NLLLoss()

mask_prob = 0.0

omega_a = 10.0
omega_b = 90.0

b_offset_a = 0.1
b_offset_b = 1.0

out_adaptive_tau_mem_mean = 20.0
out_adaptive_tau_mem_std = 5.0

model = snn.models.SimpleResRNN(
    input_size=input_size,
    hidden_size=hidden_size,
    output_size=num_classes,
    adaptive_omega_a=omega_a,
    adaptive_omega_b=omega_b,
    adaptive_b_offset_a=b_offset_a,
    adaptive_b_offset_b=b_offset_b,
    out_adaptive_tau_mem_mean=out_adaptive_tau_mem_mean,
    out_adaptive_tau_mem_std=out_adaptive_tau_mem_std,
    label_last=label_last,
    mask_prob=mask_prob,
    output_bias=False,
).to(device)

model = torch.jit.script(model)

################################################################
# Optimizer and logging
################################################################

optimizer_lr = 1e-3
gradient_clip_value = 1.0

optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_lr)

epochs_num = 150

scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1 - epoch / epochs_num)

rand_num = random.randint(1, 10000)
start_time = datetime.now().strftime("%m-%d_%H-%M-%S")

opt_str = "{}_Adam({:.4f}),NLL,script-fgi,LinLR,LL({})".format(rand_num, optimizer_lr, label_last)
net_str = "{},{},{},bs={},ep={}".format(input_size, hidden_size, num_classes, batch_size, epochs_num)
unit_str = "BRF(omega{:.1f}-{:.1f},b{:.1f}-{:.1f})_LI({:.1f},{:.1f})".format(
    omega_a, omega_b, b_offset_a, b_offset_b, out_adaptive_tau_mem_mean, out_adaptive_tau_mem_std
)
comment = ",".join([opt_str, net_str, unit_str])

writer = SummaryWriter(comment=comment)

save_path = Path("models")
save_path.mkdir(exist_ok=True)
save_ckpt_path = save_path / ("{}_".format(start_time) + comment + ".pt")
save_init_path = save_path / ("{}_init_".format(start_time) + comment + ".pt")

torch.save({"model_state_dict": model.state_dict()}, save_init_path.as_posix())

################################################################
# Training loop
################################################################

iteration = 0
min_val_loss = float("inf")
loss_value = 1.0

run_time = tools.PerformanceCounter()
run_time.reset()

for epoch in range(epochs_num + 1):

    model.eval()
    with torch.no_grad():
        val_loss = 0.0
        val_correct = 0

        for inputs, targets in tqdm(
            val_loader,
            desc=f"Epoch {epoch:03d} [val]",
            leave=False,
            dynamic_ncols=True,
        ):
            input_seq = inputs.permute(1, 0, 2).to(device)
            target = targets.to(device)

            outputs, _, _ = model(input_seq)
            loss = tools.apply_seq_loss(criterion=criterion, outputs=outputs, target=target)

            val_loss += loss.item()
            batch_correct = tools.count_correct_predictions(outputs.mean(dim=0), target)
            val_correct += batch_correct

        val_loss /= len(val_loader)
        val_accuracy = (val_correct / val_dataset_size) * 100.0

        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/val", val_accuracy, epoch)

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": loss_value,
                },
                save_ckpt_path.as_posix(),
            )

        test_loss = 0.0
        test_correct = 0
        test_total_spikes = 0.0

        for inputs, targets in tqdm(
            test_loader,
            desc=f"Epoch {epoch:03d} [test]",
            leave=False,
            dynamic_ncols=True,
        ):
            input_seq = inputs.permute(1, 0, 2).to(device)
            target = targets.to(device)

            outputs, _, sop = model(input_seq)
            loss = tools.apply_seq_loss(criterion=criterion, outputs=outputs, target=target)

            test_loss += loss.item()
            test_correct += tools.count_correct_predictions(outputs.mean(dim=0), target)
            test_total_spikes += sop.item()

        test_loss /= len(test_loader)
        test_accuracy = (test_correct / test_dataset_size) * 100.0
        avg_spikes = test_total_spikes / test_dataset_size

        writer.add_scalar("Loss/test", test_loss, epoch)
        writer.add_scalar("Accuracy/test", test_accuracy, epoch)
        writer.add_scalar("Spikes/test", avg_spikes, epoch)

    if epoch == epochs_num:
        break

    model.train()
    total_loss = 0.0
    total_correct = 0

    for inputs, targets in tqdm(
        train_loader,
        desc=f"Epoch {epoch:03d} [train]",
        leave=False,
        dynamic_ncols=True,
    ):
        input_seq = inputs.permute(1, 0, 2).to(device)
        target = targets.to(device)

        optimizer.zero_grad()

        outputs, _, sop = model(input_seq)
        loss = tools.apply_seq_loss(criterion=criterion, outputs=outputs, target=target)

        loss.backward()

        if gradient_clip_value > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)

        optimizer.step()

        iteration += 1
        loss_value = loss.item()
        total_loss += loss_value
        total_correct += tools.count_correct_predictions(outputs.mean(dim=0).detach(), target)

    scheduler.step()

    avg_loss = total_loss / len(train_loader)
    train_accuracy = (total_correct / train_dataset_size) * 100.0

    writer.add_scalar("Loss/train", avg_loss, epoch)
    writer.add_scalar("Accuracy/train", train_accuracy, epoch)

    print(
        f"Epoch {epoch:03d} | "
        f"Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | Val Acc: {val_accuracy:.2f}% | "
        f"Test Acc: {test_accuracy:.2f}%"
    )

writer.close()
