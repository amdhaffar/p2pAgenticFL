Here is a prompt you can paste into Codex (or any code model) to generate the full source code.

You can adjust dataset/model details if needed, but this is already aligned with your MSc topic and previous design.

---

**PROMPT FOR CODEX:**

You are an expert Python and PyTorch engineer.
Write clean, well-structured, and well-commented code for an MSc research prototype on:

> “Peer-to-Peer Federated Agentic Learning (P2P-FAL) in Pure Python + PyTorch”

The code must be fully runnable as a standalone script.

### High-Level Requirements

Implement in **Python 3** with **PyTorch** and **torchvision** only (plus standard library). No other external dependencies.

The script should:

1. Load a standard vision dataset (e.g., MNIST or CIFAR-10) using `torchvision.datasets`.

2. Partition the dataset into multiple clients (nodes), with an option for **IID** and **non-IID** partitions.

3. Implement:

   * A **baseline peer-to-peer federated learning (P2P FL)** system (no agents, just simple gossip-style averaging).
   * An **agentic P2P-FAL system**, where each node is controlled by an **AgentController** that:

     * Maintains peer trust/quality scores.
     * Selects which peers to communicate with.
     * Computes trust-weighted parameter aggregation.
     * Updates trust based on validation performance.

4. Run both systems and compare:

   * Convergence (accuracy vs. rounds).
   * Communication pattern (basic statistics).
   * Robustness in a simple “bad node” scenario (some nodes send low-quality or stale updates).

Print clear results to the console.

---

### Architecture and Components

Implement the following components as Python classes and functions in a single file.

#### 1. Model

* Define a simple CNN model in PyTorch, e.g.:

  ```python
  class SimpleCNN(nn.Module):
      # suitable for MNIST (1x28x28) or CIFAR-10 (3x32x32)
  ```

* It should be small enough to train quickly but non-trivial (conv + pooling + FC).

#### 2. Dataset Loading and Partitioning

* Use `torchvision.datasets.MNIST` or `CIFAR10`.
* Normalize appropriately.
* Implement two partitioning modes:

  * **IID:** Randomly assign samples uniformly to N nodes.
  * **Non-IID:** Each node gets a skewed label distribution (e.g., each node has 2 dominant labels).
* Create:

  * A list of train datasets (one per node).
  * A global test dataset used by all nodes.
  * Optionally a small validation dataset per node (can be carved out of its train subset).

Provide a helper function like:

```python
def create_federated_partitions(dataset, num_nodes, iid=True, noniid_classes_per_node=2):
    """
    Returns: list of train Subsets, list of val Subsets (or None), global test Dataset
    """
```

#### 3. Node (Baseline)

Create a `Node` class that encapsulates local training and evaluation:

```python
class Node:
    def __init__(self, node_id, model_fn, train_dataset, device="cpu",
                 batch_size=64, lr=0.01):
        # stores id, model, optimizer, loss fn, DataLoader, etc.

    def get_parameters(self) -> dict:
        # return a copy of state_dict on CPU

    def set_parameters(self, params: dict):
        # load given state_dict

    def local_train(self, local_epochs: int = 1):
        # standard mini-batch SGD on local train_loader

    def evaluate(self, data_loader) -> float:
        # return accuracy (0.0–1.0)
```

#### 4. Network (Simulated P2P Topology)

Implement a simple in-memory simulator for the P2P network:

```python
class Network:
    def __init__(self, nodes, topology="ring", fanout=2):
        # nodes: list of Node objects (or AgenticNode)
        # topology: "ring" or "random"
        # fanout: number of peers per node per round (for random topology)

    def get_peers(self, node_id: int) -> list[int]:
        # returns a list of peer node IDs based on topology
```

Topologies:

* `"ring"`: node i has peers (i-1) and (i+1) mod N.
* `"random"`: node i gets `fanout` random peers (excluding itself).

#### 5. Baseline P2P FL Loop

Implement a function:

```python
def average_parameters(param_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    # simple unweighted average of parameters across supplied dicts
```

Implement:

```python
def run_baseline_p2p_fl(nodes, network, test_loader,
                        num_rounds=50, local_epochs=1) -> list[float]:
    """
    For each round:
      1. Each node runs local_train(local_epochs).
      2. For each node:
         - Get its peers from network.get_peers(node.id).
         - Collect its own and its peers' parameters.
         - Compute average_parameters.
      3. Update each node's parameters with its averaged params.
      4. Evaluate global performance (average test accuracy across nodes).
    Return a list of average accuracies per round.
    """
```

Print per-round average accuracy and return the history.

#### 6. AgentController (Agentic Logic)

Create an `AgentController` class that maintains a simple “trust score” per peer and uses that for peer selection and aggregation:

```python
class AgentController:
    def __init__(self, node_id: int, num_nodes: int,
                 init_trust: float = 1.0, min_trust: float = 0.1, max_trust: float = 5.0):
        # maintain self.trust: dict[peer_id -> trust_score]

    def select_peers(self, candidate_peers: list[int], k: int = 2) -> list[int]:
        """
        Select top-k peers by trust score from candidate_peers.
        Return a subset list of peer IDs.
        """

    def decide_communicate(self, current_round: int, loss_trend=None) -> bool:
        """
        Simple heuristic for now: always return True (always communicate).
        (Keep extensible for future more complex logic.)
        """

    def update_trust(self, peer_id: int, delta: float):
        """
        Increase or decrease trust based on ‘delta’ (e.g., improvement or degradation in val accuracy).
        Clip to [min_trust, max_trust].
        """

    def aggregation_weights(self, selected_peers: list[int]) -> dict:
        """
        Return a dict of weights for {'self', peer_id1, peer_id2, ...}
        Use trust scores to weight peers; self gets base weight of 1.0.
        Normalize weights to sum to 1.
        """
```

#### 7. AgenticNode

Extend `Node` for agentic P2P-FAL:

```python
class AgenticNode(Node):
    def __init__(self, node_id, model_fn, train_dataset, val_dataset,
                 num_nodes, device="cpu", batch_size=64, lr=0.01):
        super().__init__(...)
        self.agent = AgentController(node_id=node_id, num_nodes=num_nodes)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    def evaluate_val(self) -> float:
        return self.evaluate(self.val_loader)

    def aggregate_with_weights(self,
                               self_params: dict,
                               peer_params_dict: dict[int, dict],
                               weights: dict) -> dict:
        """
        Return new parameters dict as weighted sum of self_params and peer_params_dict
        using ‘weights’ mapping.
        """
```

#### 8. Agentic P2P-FAL Training Loop

Implement:

```python
def run_agentic_p2p_fal(nodes, network, test_loader,
                        num_rounds=50, local_epochs=1,
                        max_peers=2, trust_step=0.1) -> list[float]:
    """
    For each round:
      1. Each node runs local_train(local_epochs).
      2. Each node:
         a. Optionally evaluates val accuracy before aggregation (val_before).
         b. Uses AgentController to:
            - get candidate_peers = network.get_peers(node.id)
            - selected_peers = select_peers(candidate_peers, k=max_peers)
         c. Get own parameters and selected peers' parameters.
         d. Compute weights = agent.aggregation_weights(selected_peers).
         e. Compute new_params via weighted aggregation.
         f. Temporarily set new_params and evaluate val_after.
         g. Compute delta = val_after - val_before.
         h. For each selected peer:
              - if delta > 0: agent.update_trust(peer, +trust_step)
              - if delta < 0: agent.update_trust(peer, -trust_step)
         i. Keep new_params as this round’s model.
      3. Evaluate global performance (average test accuracy).
    Return list of average accuracies per round.
    """
```

Note: It is acceptable to reapply `new_params` after trust update for clarity.

#### 9. “Bad Node” Scenario

Add an optional mode where some nodes behave badly, e.g.:

* They do no local training (always send stale parameters), or
* They add random noise to their parameters before sharing.

You can implement this via a flag on the node (e.g., `is_bad: bool`) and modify `get_parameters()` to sometimes return noisy parameters for bad nodes.

Run experiments with and without bad nodes and show how the agentic method’s trust mechanism downweights them over time.

#### 10. Experiment Runner / `main()`

At the bottom of the script, implement:

```python
def main():
    # configuration parameters
    num_nodes = 10
    num_rounds = 30
    local_epochs = 1
    iid = False  # test non-IID as default for federated scenario

    # 1) load dataset
    # 2) create federated partitions
    # 3) create nodes and networks for:
    #    - baseline P2P FL (Node)
    #    - agentic P2P-FAL (AgenticNode)
    # 4) run run_baseline_p2p_fl(...)
    # 5) run run_agentic_p2p_fal(...)
    # 6) print and compare:
    #    - final accuracies
    #    - optionally per-round summaries

if __name__ == "__main__":
    main()
```

Make sure:

* The script runs end-to-end.
* It prints clear logs such as:

  * `[Baseline] Round X: avg accuracy = ...`
  * `[Agentic] Round X: avg accuracy = ...`
  * Summary at the end.

Add docstrings and inline comments explaining each step clearly, since this is for an MSc thesis prototype.

Make the code **easy to modify**: configuration at the top (dataset choice, number of nodes, IID vs non-IID, number of “bad” nodes, etc.).

Finally, ensure everything is in one file and runnable with:

```bash
python p2p_agentic_fl.py
```

Generate the complete source code now.
