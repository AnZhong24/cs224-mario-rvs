# Offline training corpora

Each seed-360X ZIP contains the final stage-level fitting inputs from one independently seeded search (3601, 3602 or 3603). The archives total about 54 MiB. The game stages were available during training. The registered fresh timings and input omissions are in the separate evaluation schedule. [Evaluation schedule](../evidence/confirmation-registration.json)

| Archive member | Contents |
|---|---|
| `<world>-<stage>/phase_<n>.npz` | Recorded visual fingerprints, pooled image features, actions, rewards, episode bounds, and visual entrance cues |
| `manifest.json` | Ordered stage IDs, per-shard SHA-256 digests, counts of positive transitions, and expected model digests for each learner |
| `routing.npz` | Entrance templates and observation fingerprints for the first-frame stage choice |
| `probe_inputs.json` | Source-stage release times and candidate action prefixes used to learn the identification probes |
| `identify.npz` | Chosen action prefixes and the observed screens used to distinguish stages after each prefix |

A recorded trajectory has two alternate continuations for every 32nd action. Each branch inherits its parent's four observation–action pairs. The training script reconstructs that history before labeling actions by whether a flag appears later in the episode. RvS fits on successful transitions. Cloning counts every action. Fitted double Q uses observed rewards and successor states. The fitter checks the input shard and output model hashes against the original experiment.

The original corpus collection used bounded simulator search. For ambiguous entrances the final corpus includes new continuations after the identification probe. The maze castles also use earlier stage-local route proposals and a calibrated release on 4-4. The search budgets and training exposure are documented in the original experimental records. The separate route-assisted course submission has its own training history. [Full report](../reports/report.pdf)

## Controlled held-out study

`heldout-training.zip` contains six source recordings for each of seeds 1301–1303. The first five are standalone source stages, and the sixth is continuous World 1. Each recording has its original checksum and a ledger of search calls, opening-delay setup, planned actions, and recorded transitions. No training file contains stage 3-2 or 8-1. The original complete-data model hashes allow independent verification of the 50k endpoint. The evaluator uses exactly the same source-file prefix for both learners at a given seed and step cap.
