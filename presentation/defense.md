# TA interview preparation

Each student should identify their own code, experiment or analysis and demonstrate it from the public checkout. The team has not yet supplied verified individual credits.

| Question | Evidence to explain |
|---|---|
| Why is this offline RL? | The dataset contains transitions and achieved outcomes. We use future reward to select actions at deployment. Derive the conditional likelihood, then the discrete successful-action count used in Mario. |
| How does the paper differ from our implementation? | Explain the paper’s goal/reward conditioning and feedforward MLP. Our binary future-flag label, count table and visual fallback change the representation. A truncated failure label can be wrong for a longer rollout. |
| What makes the double-Q baseline fair? | Both offline learners see the same recorded experience at each cap, including failed branches. Explain online action selection, the lagged target and how the four-step history is reconstructed at a fork. Distinguish this control from the separately pretrained course DDQN. |
| What did the ablation remove? | Goal-blind cloning includes the unsuccessful branches when counting actions. The identification ablation is a separate test: identical probes, different use of the resulting observation. |
| How can distance improve while the pass rate stays zero? | One better approach to an early obstacle can increase the furthest x-coordinate. Finishing requires a successful decision sequence through every later obstacle. Show the two held-out curves and compare the three seed pairs. |
| What does 97% measure? | New timing cases on 32 practiced stages. Explain the separate training-excluded maps, low missed-button result and demonstrated full-game route. |

Paper and implementation: [selected paper](https://openreview.net/forum?id=S874XAIpkR-) · [offline fitting](../rvs/training.py) · [held-out protocol](../experiments/heldout.py) · [stage routing](../rvs/routing.py).
