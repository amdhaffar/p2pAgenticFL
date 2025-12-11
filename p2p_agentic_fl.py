#!/usr/bin/env python3
"""
Peer-to-Peer Federated Agentic Learning (P2P-FAL) prototype.

This single-file script implements a minimal yet complete simulation of
federated learning in a peer-to-peer setting. Two variants are supported:

1) Baseline gossip-style federated learning (unweighted parameter averaging)
2) Agentic P2P-FAL where each node is driven by a lightweight AgentController
   maintaining trust scores for peers and performing trust-weighted
   aggregation.

The code is intentionally compact and well-commented to serve as an MSc
research prototype. Only PyTorch, torchvision, and the Python standard library
are used.

Run with:
    python p2p_agentic_fl.py

Adjust the configuration constants near the top of the file to explore IID vs
non-IID partitions, number of nodes, and bad-node behaviour.
"""
from __future__ import annotations

import argparse
import collections
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
CONFIG_DEFAULTS = dict(
    dataset="MNIST",  # "MNIST" or "CIFAR10"
    num_nodes=6,
    num_rounds=10,
    local_epochs=1,
    iid=False,
    noniid_classes_per_node=2,
    batch_size=64,
    lr=0.01,
    topology="ring",  # "ring" or "random"
    fanout=3,
    validation_split=0.1,
    bad_node_fraction=0.2,  # fraction of nodes that behave badly
    max_peers=2,
    trust_step=0.1,
    seed=42,
    subset_train_size=None,  # optionally limit training examples for speed
)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_default() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    """A small CNN suitable for MNIST (1x28x28) or CIFAR-10 (3x32x32)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7 if in_channels == 1 else 64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def get_model_fn(dataset_name: str):
    if dataset_name.upper() == "CIFAR10":
        return lambda: SimpleCNN(in_channels=3, num_classes=10)
    return lambda: SimpleCNN(in_channels=1, num_classes=10)


# ---------------------------------------------------------------------------
# Dataset loading and federated partitioning
# ---------------------------------------------------------------------------
def load_dataset(dataset_name: str, subset_train_size: int | None = None):
    """Load dataset with standard normalization and optional subsampling."""
    dataset_name = dataset_name.upper()
    if dataset_name == "CIFAR10":
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
        )
        train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
        test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    else:
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    if subset_train_size is not None and subset_train_size < len(train_ds):
        indices = list(range(len(train_ds)))
        random.shuffle(indices)
        train_ds = Subset(train_ds, indices[:subset_train_size])
    return train_ds, test_ds


def create_federated_partitions(
    dataset: Dataset,
    num_nodes: int,
    iid: bool = True,
    noniid_classes_per_node: int = 2,
    validation_split: float = 0.1,
) -> Tuple[List[Dataset], List[Dataset]]:
    """Split dataset into per-node train/val subsets.

    The caller is expected to provide a separate shared test set.
    """

    # Extract labels for stratified sampling
    targets = dataset.targets if hasattr(dataset, "targets") else dataset.dataset.targets
    targets_list = targets.tolist()
    indices_by_label: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, label in enumerate(targets_list):
        indices_by_label[int(label)].append(idx)

    for label_indices in indices_by_label.values():
        random.shuffle(label_indices)

    train_subsets: List[Dataset] = []
    val_subsets: List[Dataset] = []

    if iid:
        all_indices = list(range(len(targets_list)))
        random.shuffle(all_indices)
        splits = [all_indices[i::num_nodes] for i in range(num_nodes)]
    else:
        # Non-IID: assign specific dominant labels to each node
        labels = sorted(indices_by_label.keys())
        splits: List[List[int]] = [[] for _ in range(num_nodes)]
        for node_id in range(num_nodes):
            dominant = random.sample(labels, k=noniid_classes_per_node)
            for label in dominant:
                bucket = indices_by_label[label]
                take = len(bucket) // num_nodes
                splits[node_id].extend(bucket[node_id * take : (node_id + 1) * take])

        # If some indices are unused, distribute them round-robin
        used = set(idx for sub in splits for idx in sub)
        remaining = [idx for idx in range(len(targets_list)) if idx not in used]
        for i, idx in enumerate(remaining):
            splits[i % num_nodes].append(idx)

    for node_indices in splits:
        random.shuffle(node_indices)
        cut = int(len(node_indices) * (1 - validation_split))
        train_indices, val_indices = node_indices[:cut], node_indices[cut:]
        train_subsets.append(Subset(dataset, train_indices))
        val_subsets.append(Subset(dataset, val_indices))

    return train_subsets, val_subsets


# ---------------------------------------------------------------------------
# Node definitions
# ---------------------------------------------------------------------------
class Node:
    """Baseline node supporting local training and evaluation."""

    def __init__(
        self,
        node_id: int,
        model_fn,
        train_dataset: Dataset,
        device: str | torch.device = "cpu",
        batch_size: int = 64,
        lr: float = 0.01,
        is_bad: bool = False,
    ):
        self.id = node_id
        self.device = torch.device(device)
        self.model = model_fn().to(self.device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        self.criterion = nn.CrossEntropyLoss()
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.is_bad = is_bad

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        params = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if self.is_bad:
            # Malicious behaviour: add Gaussian noise
            params = {k: v + 0.1 * torch.randn_like(v) for k, v in params.items()}
        return params

    def set_parameters(self, params: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(params)

    def local_train(self, local_epochs: int = 1) -> None:
        if self.is_bad:
            # Skip training to simulate stale updates
            return
        self.model.train()
        for _ in range(local_epochs):
            for data, target in self.train_loader:
                data, target = data.to(self.device), target.to(self.device)
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()

    def evaluate(self, data_loader: DataLoader) -> float:
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)
        return correct / max(total, 1)


# ---------------------------------------------------------------------------
# Network simulator
# ---------------------------------------------------------------------------
class Network:
    """Lightweight P2P topology simulator."""

    def __init__(self, nodes: List[Node], topology: str = "ring", fanout: int = 2):
        self.nodes = nodes
        self.topology = topology
        self.fanout = fanout

    def get_peers(self, node_id: int) -> List[int]:
        num_nodes = len(self.nodes)
        if self.topology == "ring":
            return [((node_id - 1) % num_nodes), ((node_id + 1) % num_nodes)]
        # Random topology
        others = [i for i in range(num_nodes) if i != node_id]
        return random.sample(others, k=min(self.fanout, len(others)))


# ---------------------------------------------------------------------------
# Baseline P2P FL
# ---------------------------------------------------------------------------
def average_parameters(param_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Simple unweighted average of model parameters."""
    if not param_dicts:
        raise ValueError("No parameter dictionaries to average")
    avg_params = {k: torch.zeros_like(v) for k, v in param_dicts[0].items()}
    for params in param_dicts:
        for k, v in params.items():
            avg_params[k] += v
    for k in avg_params:
        avg_params[k] /= len(param_dicts)
    return avg_params


def run_baseline_p2p_fl(
    nodes: List[Node],
    network: Network,
    test_loader: DataLoader,
    num_rounds: int = 50,
    local_epochs: int = 1,
) -> List[float]:
    history: List[float] = []
    for rnd in range(1, num_rounds + 1):
        for node in nodes:
            node.local_train(local_epochs)

        new_params: List[Dict[str, torch.Tensor]] = []
        for node in nodes:
            peers = network.get_peers(node.id)
            peer_params = [nodes[p].get_parameters() for p in peers]
            merged = average_parameters([node.get_parameters()] + peer_params)
            new_params.append(merged)

        for node, params in zip(nodes, new_params):
            node.set_parameters(params)

        avg_acc = sum(node.evaluate(test_loader) for node in nodes) / len(nodes)
        history.append(avg_acc)
        print(f"[Baseline] Round {rnd:03d}: avg accuracy = {avg_acc:.4f}")
    return history


# ---------------------------------------------------------------------------
# Agentic Controller
# ---------------------------------------------------------------------------
class AgentController:
    """Tracks trust scores for peers and produces aggregation weights."""

    def __init__(
        self,
        node_id: int,
        num_nodes: int,
        init_trust: float = 1.0,
        min_trust: float = 0.1,
        max_trust: float = 5.0,
    ):
        self.node_id = node_id
        self.trust: Dict[int, float] = {i: init_trust for i in range(num_nodes) if i != node_id}
        self.min_trust = min_trust
        self.max_trust = max_trust

    def select_peers(self, candidate_peers: List[int], k: int = 2) -> List[int]:
        ranked = sorted(candidate_peers, key=lambda p: self.trust.get(p, 1.0), reverse=True)
        return ranked[:k]

    def decide_communicate(self, current_round: int, loss_trend=None) -> bool:
        return True

    def update_trust(self, peer_id: int, delta: float) -> None:
        self.trust[peer_id] = float(
            min(self.max_trust, max(self.min_trust, self.trust.get(peer_id, 1.0) + delta))
        )

    def aggregation_weights(self, selected_peers: List[int]) -> Dict[int | str, float]:
        weights: Dict[int | str, float] = {"self": 1.0}
        for peer in selected_peers:
            weights[peer] = self.trust.get(peer, 1.0)
        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()}


# ---------------------------------------------------------------------------
# Agentic Node
# ---------------------------------------------------------------------------
class AgenticNode(Node):
    def __init__(
        self,
        node_id: int,
        model_fn,
        train_dataset: Dataset,
        val_dataset: Dataset,
        num_nodes: int,
        device: str | torch.device = "cpu",
        batch_size: int = 64,
        lr: float = 0.01,
        is_bad: bool = False,
    ):
        super().__init__(node_id, model_fn, train_dataset, device, batch_size, lr, is_bad=is_bad)
        self.agent = AgentController(node_id=node_id, num_nodes=num_nodes)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    def evaluate_val(self) -> float:
        return self.evaluate(self.val_loader)

    def aggregate_with_weights(
        self,
        self_params: Dict[str, torch.Tensor],
        peer_params_dict: Dict[int, Dict[str, torch.Tensor]],
        weights: Dict[int | str, float],
    ) -> Dict[str, torch.Tensor]:
        new_params = {k: torch.zeros_like(v) for k, v in self_params.items()}
        for k in new_params:
            new_params[k] += weights.get("self", 0.0) * self_params[k]
            for peer_id, params in peer_params_dict.items():
                new_params[k] += weights.get(peer_id, 0.0) * params[k]
        return new_params


# ---------------------------------------------------------------------------
# Agentic P2P-FAL loop
# ---------------------------------------------------------------------------
def run_agentic_p2p_fal(
    nodes: List[AgenticNode],
    network: Network,
    test_loader: DataLoader,
    num_rounds: int = 50,
    local_epochs: int = 1,
    max_peers: int = 2,
    trust_step: float = 0.1,
) -> Tuple[List[float], Dict[int, Dict[int, int]]]:
    history: List[float] = []
    comm_stats: Dict[int, Dict[int, int]] = collections.defaultdict(lambda: collections.defaultdict(int))

    for rnd in range(1, num_rounds + 1):
        for node in nodes:
            node.local_train(local_epochs)

        new_params_per_node: List[Dict[str, torch.Tensor]] = []
        for node in nodes:
            val_before = node.evaluate_val()
            candidate_peers = network.get_peers(node.id)
            selected_peers = node.agent.select_peers(candidate_peers, k=max_peers)
            for peer in selected_peers:
                comm_stats[node.id][peer] += 1
            peer_params = {peer: nodes[peer].get_parameters() for peer in selected_peers}
            weights = node.agent.aggregation_weights(selected_peers)
            updated = node.aggregate_with_weights(node.get_parameters(), peer_params, weights)
            node.set_parameters(updated)
            val_after = node.evaluate_val()
            delta = val_after - val_before
            for peer in selected_peers:
                node.agent.update_trust(peer, trust_step if delta > 0 else -trust_step)
            new_params_per_node.append(updated)

        # Already set during loop, but keep symmetry with baseline
        for node, params in zip(nodes, new_params_per_node):
            node.set_parameters(params)

        avg_acc = sum(node.evaluate(test_loader) for node in nodes) / len(nodes)
        history.append(avg_acc)
        print(f"[Agentic]  Round {rnd:03d}: avg accuracy = {avg_acc:.4f}")
    return history, comm_stats


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
@dataclass
class ExperimentResults:
    baseline_history: List[float]
    agentic_history: List[float]
    comm_stats: Dict[int, Dict[int, int]]


def main():
    parser = argparse.ArgumentParser(description="P2P Federated Agentic Learning prototype")
    for key, value in CONFIG_DEFAULTS.items():
        parser.add_argument(f"--{key}", type=type(value) if value is not None else str, default=value)
    args = parser.parse_args()

    config = vars(args)
    set_seed(int(config["seed"]))
    device = device_default()

    print("Configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print(f"Using device: {device}")

    # Load dataset and prepare DataLoaders
    train_ds, test_ds = load_dataset(config["dataset"], subset_train_size=config["subset_train_size"])
    train_subsets, val_subsets = create_federated_partitions(
        train_ds,
        num_nodes=config["num_nodes"],
        iid=bool(config["iid"]),
        noniid_classes_per_node=int(config["noniid_classes_per_node"]),
        validation_split=float(config["validation_split"]),
    )
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)

    # Assign bad nodes
    num_bad = int(config["num_nodes"] * float(config["bad_node_fraction"]))
    bad_node_ids = set(random.sample(range(config["num_nodes"]), k=num_bad)) if num_bad > 0 else set()
    if bad_node_ids:
        print(f"Bad nodes (no training + noisy params): {sorted(bad_node_ids)}")

    model_fn = get_model_fn(config["dataset"])

    # Baseline nodes and network
    baseline_nodes = [
        Node(
            node_id=i,
            model_fn=model_fn,
            train_dataset=train_subsets[i],
            device=device,
            batch_size=config["batch_size"],
            lr=config["lr"],
            is_bad=i in bad_node_ids,
        )
        for i in range(config["num_nodes"])
    ]
    baseline_network = Network(baseline_nodes, topology=config["topology"], fanout=config["fanout"])

    # Agentic nodes and network
    agentic_nodes = [
        AgenticNode(
            node_id=i,
            model_fn=model_fn,
            train_dataset=train_subsets[i],
            val_dataset=val_subsets[i],
            num_nodes=config["num_nodes"],
            device=device,
            batch_size=config["batch_size"],
            lr=config["lr"],
            is_bad=i in bad_node_ids,
        )
        for i in range(config["num_nodes"])
    ]
    agentic_network = Network(agentic_nodes, topology=config["topology"], fanout=config["fanout"])

    print("\nRunning baseline P2P FL...")
    baseline_history = run_baseline_p2p_fl(
        baseline_nodes,
        baseline_network,
        test_loader,
        num_rounds=config["num_rounds"],
        local_epochs=config["local_epochs"],
    )

    print("\nRunning agentic P2P-FAL...")
    agentic_history, comm_stats = run_agentic_p2p_fal(
        agentic_nodes,
        agentic_network,
        test_loader,
        num_rounds=config["num_rounds"],
        local_epochs=config["local_epochs"],
        max_peers=config["max_peers"],
        trust_step=config["trust_step"],
    )

    print("\nSummary:")
    print(f"Baseline final accuracy: {baseline_history[-1]:.4f}")
    print(f"Agentic  final accuracy: {agentic_history[-1]:.4f}")

    # Communication stats
    print("\nCommunication counts (agentic):")
    for node_id, peers in comm_stats.items():
        formatted = ", ".join(f"peer {p}: {c}" for p, c in sorted(peers.items()))
        print(f"  Node {node_id}: {formatted}")

    # Simple robustness note
    if bad_node_ids:
        print("\nBad node handling demonstration complete. Trust scores (last round):")
        for node in agentic_nodes:
            print(f"Node {node.id} trust: {node.agent.trust}")


if __name__ == "__main__":
    main()
