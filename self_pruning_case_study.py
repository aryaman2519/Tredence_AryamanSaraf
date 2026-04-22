import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, gate_init: float = 0.0, gate_temperature: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gate_init = gate_init
        self.gate_temperature = gate_temperature
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / fan_in**0.5
        nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.gate_scores, self.gate_init)

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_temperature * self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gates()
        pruned_weight = self.weight * g
        return F.linear(x, pruned_weight, self.bias)


class SelfPruningMLP(nn.Module):
    def __init__(
        self,
        hidden_dims: List[int] = None,
        num_classes: int = 10,
        gate_init: float = 0.0,
        gate_temperature: float = 1.0,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]

        dims = [32 * 32 * 3] + hidden_dims + [num_classes]
        layers = []
        self.prunable_layers = nn.ModuleList()

        for i in range(len(dims) - 1):
            layer = PrunableLinear(
                dims[i],
                dims[i + 1],
                gate_init=gate_init,
                gate_temperature=gate_temperature,
            )
            self.prunable_layers.append(layer)
            layers.append(layer)
            if i < len(dims) - 2:
                layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        return self.net(x)

    def sparsity_loss(self) -> torch.Tensor:
        return torch.stack([layer.gates().sum() for layer in self.prunable_layers]).sum()

    def all_gates(self) -> torch.Tensor:
        return torch.cat([layer.gates().reshape(-1) for layer in self.prunable_layers])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloaders(data_dir: str, batch_size: int, num_workers: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def train_one_epoch(
    model: SelfPruningMLP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparsity: float,
):
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_sp = 0.0
    total_correct = 0
    total_seen = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        ce_loss = criterion(logits, labels)
        sp_loss = model.sparsity_loss()
        loss = ce_loss + lambda_sparsity * sp_loss
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_ce += ce_loss.item() * batch_size
        total_sp += sp_loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += batch_size

    return {
        "loss": total_loss / total_seen,
        "ce": total_ce / total_seen,
        "sp": total_sp / total_seen,
        "acc": 100.0 * total_correct / total_seen,
    }


@torch.no_grad()
def evaluate(model: SelfPruningMLP, loader: DataLoader, device: torch.device):
    model.eval()
    total_correct = 0
    total_seen = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += labels.size(0)

    return 100.0 * total_correct / total_seen


@torch.no_grad()
def compute_sparsity(model: SelfPruningMLP, threshold: float):
    gates = model.all_gates()
    sparse_count = (gates < threshold).sum().item()
    total_count = gates.numel()
    sparsity_pct = 100.0 * sparse_count / total_count
    return sparsity_pct, gates.detach().cpu().numpy()


@dataclass
class TrialResult:
    lambda_sparsity: float
    test_accuracy: float
    sparsity_pct: float


def run_trial(
    lambda_sparsity: float,
    args,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
):
    model = SelfPruningMLP(
        hidden_dims=args.hidden_dims,
        gate_init=args.gate_init,
        gate_temperature=args.gate_temperature,
    ).to(device)
    gate_params = []
    base_params = []
    for name, p in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(p)
        else:
            base_params.append(p)

    optimizer = torch.optim.Adam(
        [
            {"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": gate_params, "lr": args.lr * args.gate_lr_multiplier, "weight_decay": 0.0},
        ]
    )
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        if args.lambda_warmup_epochs > 0:
            warmup_scale = min(1.0, epoch / float(args.lambda_warmup_epochs))
        else:
            warmup_scale = 1.0
        epoch_lambda = lambda_sparsity * warmup_scale

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            lambda_sparsity=epoch_lambda,
        )
        test_acc = evaluate(model, test_loader, device)

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"lambda={lambda_sparsity:.6f} epoch={epoch:03d}/{args.epochs:03d} "
            f"active_lambda={epoch_lambda:.6f} train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.2f}% "
            f"test_acc={test_acc:.2f}%"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    final_test_acc = evaluate(model, test_loader, device)
    sparsity_pct, gates = compute_sparsity(model, args.sparsity_threshold)

    result = TrialResult(
        lambda_sparsity=lambda_sparsity,
        test_accuracy=final_test_acc,
        sparsity_pct=sparsity_pct,
    )
    return model, result, gates


def save_gate_histogram(gates: np.ndarray, output_path: str, title: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(gates, bins=80, range=(0.0, 1.0), color="#1768AC", edgecolor="white")
    plt.title(title)
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def build_report(results: List[TrialResult], best_plot_path: str) -> str:
    explanation = (
        "The gate for each weight is g = sigmoid(s), so every effective weight is w_eff = w * g. "
        "Adding an L1 penalty on gate values, lambda * sum(g), makes many gates expensive to keep open. "
        "During optimization, low-utility connections are pushed toward g ~ 0, which effectively removes those weights. "
        "Important connections can still keep larger gates because that improves the classification term enough to justify the sparsity cost."
    )

    header = "| Lambda | Test Accuracy (%) | Sparsity Level (%) |\n|---:|---:|---:|"
    rows = [
        f"| {r.lambda_sparsity:.6f} | {r.test_accuracy:.2f} | {r.sparsity_pct:.2f} |"
        for r in sorted(results, key=lambda x: x.lambda_sparsity)
    ]

    report = "\n".join(
        [
            "# Self-Pruning Neural Network Report",
            "",
            "## Why L1 on Sigmoid Gates Encourages Sparsity",
            explanation,
            "",
            "## Results Across Lambda Values",
            header,
            *rows,
            "",
            "## Gate Distribution (Best Model)",
            f"![Gate Distribution]({best_plot_path.replace(os.sep, '/')})",
            "",
        ]
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network on CIFAR-10")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gate-lr-multiplier", type=float, default=4.0)
    parser.add_argument("--gate-init", type=float, default=0.0)
    parser.add_argument("--gate-temperature", type=float, default=2.0)
    parser.add_argument("--lambda-warmup-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[1024, 512, 256])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3])
    parser.add_argument("--sparsity-threshold", type=float, default=1e-2)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_loader, test_loader = build_dataloaders(args.data_dir, args.batch_size, args.num_workers)

    trial_results: List[TrialResult] = []
    best_model = None
    best_gates = None
    best_accuracy = -1.0
    best_lambda = None

    for lambda_sparsity in args.lambdas:
        model, result, gates = run_trial(
            lambda_sparsity=lambda_sparsity,
            args=args,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )
        trial_results.append(result)
        if result.test_accuracy > best_accuracy:
            best_accuracy = result.test_accuracy
            best_model = model
            best_gates = gates
            best_lambda = lambda_sparsity

    result_json_path = os.path.join(args.output_dir, "results.json")
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in trial_results], f, indent=2)

    if best_model is None or best_gates is None:
        raise RuntimeError("No trial completed successfully.")

    plot_path = os.path.join(args.output_dir, "best_model_gate_distribution.png")
    save_gate_histogram(best_gates, plot_path, f"Gate Distribution (best lambda={best_lambda})")

    report_path = os.path.join(args.output_dir, "REPORT.md")
    report = build_report(trial_results, os.path.relpath(plot_path, args.output_dir))
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    best_model_path = os.path.join(args.output_dir, "best_model.pt")
    torch.save(best_model.state_dict(), best_model_path)

    print("\nFinal Results")
    for r in sorted(trial_results, key=lambda x: x.lambda_sparsity):
        print(
            f"lambda={r.lambda_sparsity:.6f} | test_acc={r.test_accuracy:.2f}% | sparsity={r.sparsity_pct:.2f}%"
        )

    print(f"\nSaved: {result_json_path}")
    print(f"Saved: {report_path}")
    print(f"Saved: {plot_path}")
    print(f"Saved: {best_model_path}")


if __name__ == "__main__":
    main()
