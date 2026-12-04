# CS224 Mario · RvS

Mario chooses the next button from examples labeled by whether it later reached the flag. When two stages have identical opening screens, the player takes a short sequence of actions, observes the new screen, and selects a stage specialist. This is a discrete adaptation of Emmons et al., *RvS: What is Essential for Offline RL via Supervised Learning?* (ICLR 2022). [Selected paper](https://openreview.net/forum?id=S874XAIpkR-)

**Held-out levels.** With the same training-step caps and source trajectories, RvS reached an average of **462.8 px on 3-2** and **328.1 px on 8-1** at the final cap. Fitted double Q reached **358.0 px** and **303.1 px**. Each learner cleared **0/66** held-out starts. The five-budget curves show distance and completion separately for each level across three training seeds. [Report](reports/report.pdf) · [Presentation](presentation/slides.pdf) · [Held-out curves](reports/source/heldout-curve.pdf) · [Interview guide](presentation/defense.md)

**RvS reached the flag on 1,118 of 1,152 fresh starts (97.0%) across 32 practiced stages.** Each of three training seeds faced the same 12 new opening timings per stage. The matched double-Q learner used the same demonstrations, actions, visual histories and stage-identification rule. [Full report](reports/report.pdf) · [One-page brief](reports/short_report.pdf) · [Side-by-side 1-2 gameplay](reports/gameplay-1-2.gif)

| Player | Clean starts | One missed button |
|---|---:|---:|
| Course DDQN checkpoint | 8/384 (2.1%) | 7/384 (1.8%) |
| Fitted double Q with active stage identification | 1,042/1,152 (90.5%) | 279/1,152 (24.2%) |
| RvS with fixed stage choice after the same probe | 1,004/1,152 (87.2%) | 316/1,152 (27.4%) |
| RvS with active stage identification | **1,118/1,152 (97.0%)** | **341/1,152 (29.6%)** |

On the eight stages with ambiguous entrances, observing the result of the probe improved RvS from 174/288 to 288/288 clean clears. A separate transfer experiment recorded 0/1,452 clears on unrelated maps. The continuous-game submission uses an earlier demonstrated route for recognized 1-1 openings and cleared 32 stages for 391,800 points. The stage selector alone cleared one stage in continuous play. [Confirmation counts](evidence/confirmation-summary.json) · [Submission verification](evidence/submission-verification.json)

## Start here

Use Python 3.13. The course environment uses a patched NES emulator. Its original Linux and Windows wheels and source archive are under `vendor/wheels/`. From the repository root on Linux:

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The offline fitter uses NumPy. Running the native game uses the course environment. The course verifier imports PyTorch and runs on CPU. The original DDQN trainer can use a GPU.

```sh
make audit                              # recompute the reported counts from episode records
make fit                                # refit RvS from the first seed and check all 32 model hashes
python -m experiments.evaluate --stage 1-2
make baseline                           # supplied DDQN: 2 stages, 38,650 points
make submission                         # course submission: 32 stages, 391,800 points
```

## Reproduce the held-out learning curves

Install Matplotlib with `uv pip install matplotlib==3.11.2`, then run `make heldout WORKERS=4`. This fits both methods from the archived source recordings at caps of 4k, 12k, 18k, 25k and 50k simulator decisions, scores 3-2 and 8-1, and checks the final models and action traces. It also fits the goal-blind cloning control at the final cap. Per-episode rows and generated figures are written under `build/`. To render the published evidence without rerunning the emulator, use `python -m experiments.heldout_figure --output build/heldout-figure`. [Source and budget accounting](experiments/heldout.py) · [Frozen episode records](evidence/heldout-learning.json)

## Reproduce the comparison

The stage experiment starts from the recorded offline training corpora. Each seed archive contains all 32 stages, the training-side probe inputs, and the registered model hashes. The commands below rebuild both learners for seed 3601 and run the same test cases. Use seeds 3602 and 3603 to repeat the comparison. [Dataset format and provenance](datasets/README.md)

```sh
python -m experiments.train --seed 3601 --method rvs
python -m experiments.train --seed 3601 --method double_q
python -m experiments.evaluate --model build/rvs-3601.pt --workers 4
python -m experiments.evaluate --model build/double_q-3601.pt --workers 4
python -m experiments.evaluate --model build/rvs-3601.pt --fixed-stage --workers 4
python -m experiments.evaluate --model build/rvs-3601.pt --condition missed --workers 4
python -m experiments.probes --seed 3601
```

`--method bc` fits unconditioned behavior cloning. `--output build/episodes.json` on the evaluator saves each opening, assigned omission, flag and episode length. The standard seed-3601 RvS player clears 375/384 clean starts. The course checkpoint uses this seed's stage selector as one of its two components.

## Repository layout

| Directory | Contents |
|---|---|
| [baseline/](baseline/) | Original course environment, DDQN, training and verification scripts, supplied checkpoint |
| [rvs/](rvs/) | Offline fitting, pixel-history policy, active stage routing, and full-game policy |
| [experiments/](experiments/) | Commands for fitting, evaluation, probe selection, result auditing and course verification |
| [datasets/](datasets/) | Three frozen training corpora, including success and failure trajectories |
| [evidence/](evidence/) | Registered evaluation schedule, episode records and study summaries |
| [artifacts/](artifacts/) | Previously verified course submission ZIP |
| [reports/](reports/) | Five-page report, one-page brief, editable LaTeX source and gameplay |
| [tests/](tests/) | Regression test for RvS and the two matched offline controls |

To train the original online DDQN, run `(cd baseline && python train.py)`. It continues from the supplied checkpoint by default. The archived course instructions describe its settings. [Baseline instructions](baseline/STARTER.md)

## Development and report

Run `python -m unittest discover -s tests` to refit and check the three learners on one stage. Continuous integration runs this check, the episode audit and Ruff. With pdfLaTeX and the packages listed in the report source installed, `make report` builds both PDFs under `build/report/`. Run `make slides` to build the eight-slide presentation. The offline corpora support both the held-out learning curves and the all-stage experiment. [Report source](reports/source/report.tex)

The baseline files and patched emulator come from the CS224 starter kit v1.1. The report records the automated contributions. Individual student credits require confirmation.
