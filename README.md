<div align="center">

# GENESIS

### Generative Exploration via Stochastic Inference in Monte Carlo Tree Search for Automatic Heuristic Design

**Accepted at the NeurIPS 2026 Workshop on Machine Learning and Operations Research (ML × OR)**

[![OpenReview: PDF](https://img.shields.io/badge/OpenReview-PDF-b31b1b?labelColor=555555)](https://openreview.net/pdf?id=LWps0RvENH)
![NeurIPS 2026: ML × OR](https://img.shields.io/badge/NeurIPS_2026-ML_%C3%97_OR-7e57c2?labelColor=555555)
![Python: 3.11](https://img.shields.io/badge/Python-3.11-3776ab?labelColor=555555&logo=python&logoColor=white)

</div>

## News

- **2026**: GENESIS has been accepted at the **NeurIPS 2026 ML × OR Workshop**. 🎉

## How it works

GENESIS is an uncertainty-aware Monte Carlo Tree Search framework for **LLM-based automatic heuristic design (AHD)**. An LLM writes heuristic functions for NP-hard combinatorial optimization problems (TSP, CVRP, knapsack, bin packing, ...). The performance of these heuristics behaves like samples from a high-variance stochastic process. GENESIS models this noise with Bayesian beliefs instead of averaging it away. This keeps the search from over-committing to fragile candidates and helps it surface robust ones.

- **Bayesian MCTS.** Every node carries a Normal–Inverse–Gamma (NIG) posterior over the meta-objective of its subtree. Operator nodes share a global NIG hyper-posterior.
- **Hierarchical Thompson sampling.** The search decides both *where* to expand and *which operator* to apply by sampling from local and global posteriors.
- **Assumption-Guided Reflective Expansion (AGRE).** After each expansion, the best new heuristic is critiqued at the level of its *assumptions* and refined.

<p align="center">
  <img src="assets/progressive_widening.png" width="45%" alt="Progressive widening">
  &nbsp;&nbsp;
  <img src="assets/genesis_tree.png" width="45%" alt="GENESIS adaptive branching">
</p>
<p align="center"><em>(a) Progressive widening (MCTS-AHD) limits branching through a visit-count quota. (b) GENESIS adds GEN (operator) nodes and branches adaptively through hierarchical Thompson sampling.</em></p>

The search tree contains two kinds of nodes:

| Node | Meaning | Posterior |
|---|---|---|
| **Real node** | A concrete heuristic with an observed meta-objective | Local NIG, updated by every heuristic in its subtree |
| **Operator (GEN) node** | "Expand the parent with operator *o*", one per operator per real node | Local NIG, shrunk toward the shared global hyper-posterior |

One iteration works as follows:

1. **Selection.** Start at the root. At each node, draw a value from the posterior of every real child and every operator child, then take the lowest. Choosing a real child descends the tree. Choosing an operator node stops the descent.
2. **Expansion.** Apply the chosen operator to the selected heuristic and generate *N* children.
3. **AGRE.** Refine the best child through a six-stage reflection: error signal → counterfactual failure → role-based conflict (defender / attacker / observer) → strategic abstraction → assumption repair → refinement guidance.
4. **Backpropagation.** Evaluate every new heuristic. Update the posteriors along the path to the root, and the global hyper-posterior.

The operators are as follows (code name in brackets):

| Operator | Description |
|---|---|
| **E2** (`e2`) | Idea-guided recombination of the selected heuristic with another elite one |
| **M1** (`m1`) | Structural modification: new mechanisms, equations or program parts |
| **M2** (`m2`) | Parameter variation of the selected heuristic |
| **S1** (`s1`) | Synthesis of the heuristics on the path from the root |
| **NS** (`counter`) | Novelty search: find the weaknesses of a heuristic and exploit them |
| **E1** (`e1`) | Diversity-driven generation (used for initialization) |

## Citation

```bibtex
@inproceedings{genesis2026,
  title     = {Generative Exploration via Stochastic Inference in Monte Carlo Tree Search for Automatic Heuristic Design},
  author    = {Vu Gia Nam and Nguyen Viet Anh and Pham Vu Tuan Dat and Long Doan and Huynh Thi Thanh Binh},
  booktitle = {NeurIPS 2026 Workshop on Machine Learning and Operations Research (ML{\texttimes}OR)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=LWps0RvENH}
}
```
