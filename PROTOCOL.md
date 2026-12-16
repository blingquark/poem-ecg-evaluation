# Reproduction guide

Use the commands in [README](README.md) for the main run. The release is organized by analysis rather than by the order in which the experiments were run.

## Data

Download the WFDB records and annotations from the linked repositories, follow the terms on each dataset page and cite the original data providers. Keep all files outside version control. The example paths below are relative to the repository root. The files for each record must share a stem and have their original header, signal and annotation extensions.

| Code | PhysioNet release | Example input | Lead and native rate | Scored support |
| --- | --- | --- | --- | --- |
| SOURCE | [Icentia11k 1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | `raw/icentia11k/p00/p00000/p00000_s00.hea` | single, 250 Hz | training only |
| MITBIH | [MIT-BIH Arrhythmia 1.0.0](https://physionet.org/content/mitdb/1.0.0/) | `raw/mitdb/100.hea` | MLII by name, 360 Hz | DS2, 49,317 beats, 1,837 S |
| INCART | [St Petersburg INCART 1.0.0](https://physionet.org/content/incartdb/1.0.0/) | `raw/incartdb/I01.hea` | I, 257 Hz | 175,642 beats, 1,960 S |
| SVDB | [MIT-BIH Supraventricular 1.0.0](https://physionet.org/content/svdb/1.0.0/) | `raw/svdb/800.hea` | channel 0, 128 Hz | 184,480 beats, 12,198 S |
| EDB | [European ST-T 1.0.0](https://physionet.org/content/edb/1.0.0/) | `raw/edb/e0103.hea` | channel 0, 250 Hz | exploratory direct transfer, 790,195 beats, 1,095 S |

[Configuration files](poem/config/) list the included records in cache order, grouping keys, outer tests and three inner validation groups per training split. Inner training is the complement within the outer training set. MIT-BIH excludes the four paced records and DS1 record 201, preserving 202 in DS2. There are 48,637 training beats from 21 records and 22 test records. INCART uses four patient folds. SVDB uses five record folds because subject linkage is unverified. EDB groups 90 records into 79 subjects. No EDB adaptation or model choice is supported.

**Annotation policy.** Icentia uses literal N/S/V. External mappings are NLRej→N, AaJS→S and VE→V, with B additionally mapped to N on MIT-BIH and SVDB. Other legal beats can contribute timing and templates without entering three-class training. See [axis and labels](poem/data.py) for exact symbols. Polyphase resampling maps external signals to 250 Hz. Windows shift inward at record boundaries. SVDB requires complete physical support. See [signal handling](poem/stream.py) and [grid rounding](poem/peaks.py).

## Training order

1. **Unlabeled windows.** Read only the 8,000 TRAIN subjects from a frozen 8,000 / 1,500 / 1,500 split. The two held-out source roles are unused. `train.hex` encodes TRAIN membership in ascending zero-based archive order, one bit per position, most significant bit first. Assign 512 nonoverlapping ten-second crops per subject across eligible records, without opening annotations. Fit 33 spectral statistics on complete frames from one clean crop for each of 4,096 training subjects.
2. **Pretraining.** Each epoch consumes 4,096,000 windows in patient permutations, batch 128. Stop at 160,000 updates (five epochs). Learning rate and EMA retain their 320,000-step horizon. Initial seeds for weights, order and masks are 13011, 31011 and 41011. Hide ten of twenty 125-sample blocks with no runs longer than two. Normalize by the visible median and 95th percentile absolute deviation once. Mask unsafe STFT columns before the frequency CNN. Match contextual EMA targets with Smooth L1 plus 0.1 times the masked waveform loss. Transfer the student. See [config](poem/config/ssl.json), [encoder](poem/encoder.py) and [objective](poem/objective.py).
3. **Source pool.** Permute TRAIN using NumPy seed 61, reserve 800 DEV and sample from 7,200 FIT. Choose at most four separated records per subject. The final pool covers 7,125 subjects and 26,758 records. [Sampling code](poem/pool.py) applies per-event and patient caps. N uses 80,000 dispersed and 20,000 boundary slots with refill. S event lengths 1, 2–4, 5–9, 10–19, 20–49 and ≥50 have initial quotas of 15,000, 7,500, 3,500, 2,500, 1,000 and 500. Fill deficits from remaining strata. V uses a 60,000-candidate queue. A historical source classifier at step 4,000 ranked V beats by S logit minus the larger of N and V logits. Up to 32 per patient and five per event entered the 10,000 hard slots. `hard.hex` stores just those membership bits in queue order. The remaining 20,000 V slots use the capped natural queue. An aggregate coordinate digest detects input or sequence drift. The mask reproduces this selection on the original archive. It cannot mine a new cohort.
4. **Supervision.** Fit valid-only RR statistics on 50,000 natural FIT beats and six morphology statistics on the selected FIT pool. The historical template uses at most 30 earlier complete crops, ends before the target crop and requires five references. RR features include post-beat and centered intervals. POEM adds morphology and rhythm logits before softmax. The training objective adds 0.3 times each branch cross-entropy to the fused cross-entropy. Use 6,000 updates on shuffled 160,000-row permutations. The encoder is frozen through update 600. Seeds 61, 62 and 63 are downstream runs, not three independent SSL pretrains.
5. **Adaptation.** Inherited features keep source statistics. Scratch and matched frozen readouts fit target statistics on training rows only. Each batch draws 80 group-uniform examples plus decks of 24 N, 8 S and 16 V. The objective can include λ/2 times squared distance to source parameters. Parameter interpolation uses (1−α) source + α adapted. Batch and augmentation streams preserve historical database-specific seed strings. Model selection uses seed 61 and pooled inner predictions. J averages S-AP and mean S-F1 over S-positive groups. Retain scores within 0.002 of the best. Direct transfer stays separate.
6. **Selection.** MIT uses nine candidates at step 3,000, full fine-tuning plus λ ∈ {0.001, 0.01} with α ∈ {0.25, 0.5, 0.75, 1}. Tie order is full, L2, interpolation, then lower α and λ. INCART and SVDB use 1,200, 3,000 and 6,000 steps with head tuning, full tuning and both L2 settings. Evaluate three interpolation weights only at the selected L2 endpoint. Choose family representatives then the winner, favoring fewer steps and fewer added parameters in ties. [Exact rules](poem/selection.py) and [candidate metrics](results/selection.csv) permit replay without training. Outer predictions are pooled per seed before averaging. The checks reproduce all ten locked choices.

## Additional experiments

Use separate output paths per arm, database, seed and repetition. The examples assume the main commands have completed.

```bash
python -m poem prepare work/inc --db INCART --raw raw/incartdb
python -m poem prepare work/sv --db SVDB --raw raw/svdb
python -m poem prepare work/edb --db EDB --raw raw/edb
python -m poem evaluate work/edb61 --mode direct --cache work/edb --source work/full61.pt --device cuda
python -m poem evaluate work/scratch61 --mode scratch --cache work/mit --raw raw/mitdb --device cuda
python -m poem evaluate work/fixed61 --mode fixed --cache work/mit --source work/full61.pt --device cuda
python -m poem evaluate work/budget61 --mode budget --rep 7101 --cache work/mit --source work/full61.pt --device cuda
python -m poem evaluate work/freeze61 --mode freeze-rr --cache work/mit --source work/full61.pt --device cuda
python -m poem evaluate work/swap61 --mode swap-rr --cache work/mit --source work/full61.pt --device cuda
python -m poem peaks work/xqrs61.json --db MITBIH --raw raw/mitdb --models work/adapt61 --device cuda
python -m poem.frozen work/mit E05 work/ssl/student.pt work/frozen61 --device cuda
python -m poem.paired MITBIH --left work/adapt61/predictions.npz --right work/direct61/predictions.npz
```

* **Table 3 and paired comparisons.** In [table3.csv](results/table3.csv), POEM alone denotes target-only scratch. POEM_Adapt uses the source model and selected adaptation. The direct reference in the README is JOINT_40_SEED1_E05 in [ssl.csv](results/ssl.csv). For a three-seed contrast give three files in seed order after each of `--left` and `--right`. Group bootstrap resamples are shared across arms and seeds. Use 20,000 draws, except 2,000 for Table 3 AP. Pass `--table 4` for 20,000 AP draws. [Table 3](results/paired3.csv) and [Table 4](results/paired4.csv) include archived paired intervals.
* **Table 4.** [Latest comparison](results/table4.csv) uses STMEM_TARGET with target-training statistics. STMEM_SOURCE is a sensitivity analysis on INCART and SVDB. The frozen command accepts E05 or locally generated, row-aligned float32 NumPy embeddings with widths ECGFOUNDER 4096, HEARTLANG 768 or STMEM 768. Match the record and beat order in your prepared cache, excluding 201. The external encoder extraction and pretrained assets are separate dependencies.
* **Table 5 and rhythm controls.** Use the same source command with `--student work/ssl/initial.pt` for ZERO or `--variant Head-only` for the local CNN, template and RR model without the context encoder. Evaluate with direct and fixed modes. Fixed means 3,000 steps, λ=0.01, α=1. Head-only differs from freezing the encoder. MIT freeze-rr holds rhythm parameters fixed. Swap-rr combines adapted morphology with source rhythm. For SSL ablations repeat pretraining with an [arm key](poem/config/ssl.json) and a new directory, then repeat source training and direct transfer. JOINT_40_REFERENCE is the original E05 arm. The two additional joint seeds vary SSL initialization, sampling and masks.
* **Peak robustness.** Reference annotations supply peak locations in the main tables. XQRS uses the full native lead. Rebuild features on detected peaks and match in order at 150 and 100 ms. Missed or unclassified S events count as false negatives. Extra and out-of-scope S calls count as false positives. Perturbation names are listed by `python -m poem peaks --help`. The per-record batch-64 pass can differ from the main batch-32 reference. Use [within-pass deltas](results/peaks.csv).
* **Label requests.** Use direct, budget and fixed for 0%, 10% and 100%. Run 10% with repetitions 7101, 7102 and 7103 for each seed. Hash-rank eligible reference beats before accessing their labels. Request floor(0.1 × group size), charge excluded beats and do not refill them. [Figure data](results/budget.csv) use a fixed protocol. The primary rows retain 202. The ex202 rows are a sensitivity check.
* **Units.** Results in ssl, frozen_ssl, selection and edb CSVs are fractions for F1, accuracy and AP. Other score exports use percentages, differences use percentage points, and no-S false positives are per 1,000 beats. The component batch in [controls.csv](results/controls.csv) gives SVDB direct S-F1 62.47%, compared with 62.46% for the main direct reference. Use the matching reference for each analysis.

## Coverage

[Baseline modules](poem/baselines/) expose signal transforms, LDA and SVM methods, Wang and Zahid components. They are building blocks. The original full baseline orchestration, XResNet port, external foundation models, historical hard-mining classifier, and machine-specific profiling harness are excluded. [Timing](results/timing.csv) provides nine per-record medians per setting with identifiers removed. [Cost](results/cost.csv) uses their summed time excluding I/O divided by 22,405 beats on an RTX 5070. [Parameter counts](results/parameters.csv) distinguish active and loaded weights. These are measured observations, not runtime guarantees.

The scoring and training tools are for research. No prospective evaluation or clinical use is established. Keep local checkpoints, caches and row-level outputs private. Obtain third-party data and weights from their providers.
