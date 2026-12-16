# POEM · Single-lead ECG beat classification

**Research code · version 1.0.0 · revision through 16 December 2026**

POEM combines a masked time–frequency encoder with local morphology, a beat template and RR intervals. It predicts N, S and V at specified beat locations. This repository contains an executable reconstruction of the POEM pipeline and aggregate evidence for the revised paper. The task is retrospective and uses future signal context.

| Pooled S-F1 (%) | MIT-BIH DS2 | INCART | SVDB |
| --- | ---: | ---: | ---: |
| Direct transfer | 50.33 | 40.87 | 62.46 |
| Adapted, inner selection | 44.06 | 60.51 | 64.23 |
| Adapted, XQRS end to end | 43.48 | 45.44 | 55.16 |

Each cell averages three downstream seeds after pooling held-out predictions within each seed. These are archived study results. The automatic-peak experiment uses its own reference pass and includes missed beats and extra detections. Adaptation reduced S-F1 on MIT-BIH. See [protocol and experiments](PROTOCOL.md) for splits, controls, interpretation and exclusions.

## Check the release without clinical data

Run commands from the repository root in a fresh Python 3.11 environment. The study used Python 3.11.15 and PyTorch 2.11.0+cu128. For GPU work install a matching CUDA build of PyTorch before installing the pinned requirements. CPU is the default.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m poem.tables
python -m poem smoke work/smoke
python -m poem_eval work/smoke/predictions.csv
```

The smoke run writes synthetic WFDB records, builds 128 windows, executes one update each of pretraining, source supervision and adaptation, reloads the saved model and scores 18 held-out beats. It checks the 908,094-parameter Full model. Use a fresh output path for each run. The synthetic scores have no scientific meaning.

`python -m poem.tables` rebuilds summaries from [aggregate exports](results/). Expected equal-weight adapted means are 56.27% S-F1, 81.74% macro-F1 and 96.21% accuracy. Tests also replay the 144 inner candidates across ten splits and check the nine-record timing aggregation. These checks require no model weights. For the original standard-library scorer and 12-beat example see [EVALUATION.md](EVALUATION.md).

## Run POEM from WFDB records

Obtain the data from the [database links and layout guide](PROTOCOL.md#data). Put decompressed records in the indicated directories or change the paths. The float32 SSL wave cache alone takes about 38.1 GiB. Allow additional space for raw files, target caches, checkpoints and predictions. Full training is compute intensive. Commands below use CUDA with BF16.

```bash
python -m poem windows work/windows --raw raw/icentia11k
python -m poem pretrain work/ssl --cache work/windows --device cuda
python -m poem prepare work/fit --db SOURCE --raw raw/icentia11k
python -m poem source work/full61.pt --cache work/fit --student work/ssl/student.pt --seed 61 --device cuda
python -m poem prepare work/mit --db MITBIH --raw raw/mitdb
python -m poem evaluate work/direct61 --mode direct --cache work/mit --source work/full61.pt --seed 61 --device cuda
python -m poem select work/choices --cache work/mit --source work/full61.pt --device cuda
python -m poem evaluate work/adapt61 --mode selected --choices work/choices --cache work/mit --source work/full61.pt --seed 61 --device cuda
python -m poem_eval work/adapt61/predictions.csv
```

Repeat source training and evaluation for seeds 62 and 63, changing the filenames, seed and output directories together. Reuse the seed-61 choices within the same database. For INCART and SVDB repeat preparation, selection and evaluation with their database codes and separate paths. EDB supports direct transfer only.

* To reuse the paper's selected settings, skip `select` and replace `--mode selected --choices work/choices` with `--mode locked`. This still trains each outer model. No test labels enter selection.
* To resume SSL from the last 2,000-step checkpoint, repeat the same pretraining command with `--resume` and unchanged inputs. Downstream commands save completed endpoints. Interrupted downstream runs require a fresh output path.
* `evaluate` produces local predictions, scores and, for adapted runs, one model per fold. The CSV uses fractions. Each JSON score is for one downstream seed. See [additional experiments](PROTOCOL.md#additional-experiments) for the SSL ablations, controls, frozen heads, XQRS, label budgets and paired comparisons.

## Scope and validation

The public implementation shares the study's model definitions and numerical routines with portable data and training drivers. We checked the reference encoder and head initialization against saved study tensors, replayed the 160,000-beat selection from cached candidates, checked target coordinates on the three benchmark databases and counted 790,195 EDB targets. The CPU smoke test exercises the public code. The full GPU matrix has not been rerun from this release. Execution environment, precision, kernel ordering and historical random streams can affect the numbers.

The repository excludes ECG data, beat-level outputs, learned weights, private paths and experiment-management scripts. Two positional masks preserve the training split and hard-example selection. Rebuilding the historical mining classifier and running every third-party baseline from scratch are outside this release. See [coverage and dependencies](PROTOCOL.md#coverage) before interpreting the aggregate comparisons.
