# CAESG

**Change-Aware Event-State Graph Learning Framework for Next Activity Prediction**

CAESG predicts the next activity from the events observed so far in a case. Two prefixes can contain the same activities in the same order, yet differ in who performed them or how long a handoff took. CAESG represents those differences on directed edges and uses them to decide which earlier events matter for the prediction.

## Quick Start

**1. Install the environment.** Run the following from the repository root with Python 3.10 or later. The commands below use Bash.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Supply a CSV event log.** Place the prepared Receipt log at `dataset/Receipt.csv`. Use one row per event, with `case` for the case ID, `concept:name` for the activity and `time:timestamp` for the timestamp. The Receipt preset also uses `org:resource` and `org:group` when available.

**3. Train and evaluate on the full log.** This command runs one complete three-fold experiment. The default device uses CUDA when available and CPU otherwise. Pass `--device cpu` to select CPU explicitly.

```sh
python -m caesg.train --dataset Receipt --data-dir dataset \
  --output-dir results/receipt
```

Open `results/receipt/Receipt/summary.csv` for fold scores and their average. The `accuracy` and `f1` columns give test accuracy and macro-F1. Each `fold_*/` directory contains the selected checkpoint, preprocessing state, case split and per-prefix test predictions. Choose a fresh output directory for another run.

## Main Experiment

The paper evaluates eight logs. For each dataset ID below, the trainer expects `dataset/<ID>.csv`, except for `Helpdesk`, which reads `Helpdesk_normalized.csv`. Each preset uses `case`, `concept:name` and `time:timestamp` as required fields. Additional event attributes are listed in `caesg/config.py`.

| Event logs | Dataset IDs |
| --- | --- |
| [BPI Challenge 2020](https://data.4tu.nl/collections/_/5065541/1) | `BPIC_2020_D`, `BPIC_2020_I`, `BPIC_2020_Pe`, `BPIC_2020_Pr`, `BPIC_2020_R` |
| [BPI Challenge 2013, closed problems](https://data.4tu.nl/articles/_/12714476/1) | `BPI_Challenge_2013_C` |
| [Helpdesk](https://data.4tu.nl/articles/_/12675977/1) | `Helpdesk` |
| [Receipt](https://data.4tu.nl/articles/_/12709127/1) | `Receipt` |

The paper repeats case-level three-fold cross-validation five times. Each fold reserves 15% of its non-test cases for validation. Prefixes start at two observed events and target the next recorded activity. Training uses one graph layer, 64-dimensional embeddings and hidden states, dropout 0.2, and AdamW with learning rate 0.001 and batch size 64. Early stopping selects the lowest validation loss with patience 10 and a maximum of 100 epochs.

The example below uses the release defaults (20 time bins and a look-back window of 32 events) for all eight logs. Seeds 42–46 are example seeds for case splitting and model initialization. For each log, average the five `Average` rows in its `summary.csv` files to obtain accuracy and macro-F1 across repetitions.

```sh
(
  set -e
  for seed in 42 43 44 45 46
  do
    for log in BPIC_2020_D BPIC_2020_I BPIC_2020_Pe BPIC_2020_Pr BPIC_2020_R BPI_Challenge_2013_C Helpdesk Receipt
    do
      python -m caesg.train --dataset "$log" --data-dir dataset \
        --folds 3 \
        --seed "$seed" --split-seed "$seed" --output-dir "results/run-$seed"
    done
  done
)
```

## Framework

![CAESG architecture showing event-state graph construction, change-conditioned message passing and next-activity prediction](assets/framework.png)

*Figure 1. Overview of CAESG for next-activity prediction.*

1. **Construct the graph.** Each occurrence becomes an event-state unit (ESU) that combines its activity, attributes, timing and position. Each incoming edge describes the change from an earlier event through the state difference, learned activity-pair strength, positional lag, elapsed time and attribute changes.
2. **Pass messages.** The edge representation shapes both the message content and its weight. A gate weights the immediate predecessor, while attention aggregates earlier events inside the look-back window.
3. **Predict the next activity.** The classifier combines the latest event state, the mean state across the prefix and the difference between the last two states. A learned transition prior uses the full observed prefix to adjust the candidate activity scores.

## Hyperparameter Sensitivity

![Accuracy and macro-F1 on BPIC 2020 travel permits as the time-bin count and look-back window vary](assets/sensitivity.png)

*Figure 2. Hyperparameter sensitivity on BPIC 2020 travel permits.*

On the BPIC 2020 travel permits log (`BPIC_2020_Pe`), **B** controls the number of quantile time bins (`--time-bins`), and **W** limits how many event positions an edge can look back (`--history-window`). Both accuracy and macro-F1 peak at **B = 30** in the time-bin sweep and **W = 16** in the window sweep. The shaded bands are illustrative.

## Code Structure

```text
caesg/
  config.py          Dataset schemas and training defaults
  data.py            Event encoding, prefix extraction and batching
  model.py           Event-state encoder, directed graph layers and readout
  train.py           Case splits, training, evaluation and checkpoint loading
tests/               Unit tests for data, model and evaluation metrics
assets/              Framework and hyperparameter figures
requirements.txt     Python dependencies
```
