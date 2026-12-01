# Opponent history in offer-only negotiation

Can an agent make better offers by learning from a particular opponent’s past decisions? This project compares four agents to test when response history improves payoff, when changes in the opponent’s willingness to accept make that history misleading, and whether updating after rejection helps. The main evidence comes from controlled simulations. A separate, exploratory analysis measures how well the models predict held-out human responses from CaSiNo.

- [Read the findings](experiments/FINDINGS.md) for the main results and their limitations.
- [Reproduce the core experiments](#set-up) with the pinned environment and [run commands](#reproduce-the-results).
- [Inspect the frozen design](experiments/DESIGN.md) for the data splits, evaluation plan, and uncertainty estimates.

The agents score allocations using both players’ item priorities. The shared contextual acceptance model uses the opponent’s normalized payoff, the change in that payoff from the previous formal offer, whether a previous formal offer exists, and the number of prior chat messages. The simulation uses a fixed proxy for chat count.

## Set up

Use **Python 3.12** and `pip`. Run the following commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

These commands use a macOS or Linux shell. In PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Everything runs on a CPU, including figure generation.

## Reproduce the results

Run the steps below from the repository root. The model and experiment scripts use the saved whole-game assignments. To reproduce the results from the included decision table, start at step 2.

### 1. Rebuild the acceptance dataset (optional)

Download the [ConvoKit CaSiNo archive](https://zissou.infosci.cornell.edu/convokit/datasets/casino-corpus/casino-corpus.zip) and extract it into `data/`.

```sh
mkdir -p data
curl --fail --location --retry 2 \
  https://zissou.infosci.cornell.edu/convokit/datasets/casino-corpus/casino-corpus.zip \
  -o data/casino-corpus.zip
```

If the host reports an expired TLS certificate, you can use the bundled decision table and start at step 2. For a raw-data rebuild, the commands below retry this specific public download and check it against the SHA-256 of the audited archive before extraction.

```sh
curl --insecure --fail --location \
  https://zissou.infosci.cornell.edu/convokit/datasets/casino-corpus/casino-corpus.zip \
  -o data/casino-corpus.zip
```

Once the archive is downloaded, verify and unpack it.

```sh
printf '%s  %s\n' 71448281f192ffcecfa05877e0aecb0b2f7c68db763b8cf8dc5f9d1010ece387 data/casino-corpus.zip \
  | shasum -a 256 -c - && python -m zipfile -e data/casino-corpus.zip data && \
  python build_acceptance_dataset.py data/casino-corpus
```

The extractor reads `conversations.json`, `utterances.jsonl`, and `speakers.json`. Check that it reports **1,172 decisions** (1,005 accepts and 167 rejects) and **25 walk-aways**.

The dataset is CaSiNo by Chawla et al. (2021), distributed under CC BY 4.0. [ConvoKit corpus documentation and license](https://convokit.cornell.edu/documentation/casino-corpus.html) · [Original paper](https://aclanthology.org/2021.naacl-main.254/)

### 2. Fit models and generate simulator scenarios

```sh
python fit_acceptance.py
python opponent_simulators.py
```

`fit_acceptance.py` fits the value-only, pooled contextual, and personalized models and saves the constant training-rate baseline. `opponent_simulators.py` fits a separate response model using simulator-training games, evaluates it on human validation decisions, and saves replay scenarios and synthetic reference histories.

### 3. Run the frozen evaluation and follow-up comparisons

```sh
python run_experiments.py
python analyze_history_contrasts.py
```

`run_experiments.py` scores the same **99 eligible human test decisions** for each predictor and evaluates **200 scenarios with 10 response seeds each** per simulation condition. `analyze_history_contrasts.py` reuses those scenarios to estimate paired payoff differences and identify the first tested budget where personalized-adaptive reaches population-adaptive in estimated payoff. Run `python check_offer_context.py` to compare the fixed and increasing chat-count proxies.

### 4. Run the checks

```sh
python -m unittest discover -v
```

The tests cover belief updates, allocation and payoff rules, episode termination, simulator replay, and which information agents can access. As a reproduction check, the pooled and personalized models should have mean test log losses of approximately **0.400** and **0.366**, respectively. The simulation summary should have **240 data rows**. Small numerical differences across platforms are expected.

On an Apple Silicon Mac, extraction through tests took **27 seconds** with single-threaded BLAS. Budget **1–3 minutes** after dependencies and data are downloaded, allowing for machine differences. The simulations vectorize payoff calculations and reuse the offer path across response seeds. For a slower run due to BLAS thread overhead, set `OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1` before running the experiment scripts.

## Files and generated results

| Stage | Main code | Inputs or outputs |
| --- | --- | --- |
| Dataset cleaning | `build_acceptance_dataset.py` | `acceptance_decisions.csv`, `walkaways.csv` |
| Frozen splits | Supplied inputs | [`splits/`](splits/) has whole-game assignments, the predictor history index, and coverage |
| Acceptance fitting | `fit_acceptance.py` | [`models/`](models/) holds fitted parameters and prior-selection results |
| Agent and simulator | `belief_update.py`, `offer_environment.py`, `opponent_simulators.py` | [`simulators/`](simulators/) holds response-model parameters, validation scores, scenarios, and synthetic histories |
| Frozen experiment tables and figures | `run_experiments.py`, `plot_experiments.py` | [Human prediction table](experiments/human_prediction.csv), [simulation summary](experiments/simulation_results.csv), and payoff versus [history](experiments/payoff_vs_reference_decisions.svg), [budget](experiments/payoff_vs_maximum_offers.svg), and [shift](experiments/payoff_vs_behavior_shift.svg) |
| Follow-up comparisons | `analyze_history_contrasts.py` | [Paired payoff plot](experiments/history_contrasts.svg), [contrast table](experiments/history_contrasts.csv), [catch-up budgets](experiments/history_catch_up.csv) |
| Chat mapping check | `check_offer_context.py` | Summary printed to the terminal. [Offer environment and sensitivity check](OFFER_ENVIRONMENT.md) |

`walkaways.csv` and `splits/coverage.csv` are audit artifacts. Saved seeds are **329** for the original split and simulator scenarios, **701** for the human identity control and bootstrap, and **702** for the frozen simulation and bootstrap. Fitting is deterministic. Follow-up contrasts reuse the frozen seed and resampling draws.

## Example episode

Run this example from the repository root. The opponent accepts any offer worth at least 16 points to them. Item priorities are listed from highest to lowest. The three chat-count values set a budget of three offers.

```python
import json
from pathlib import Path

from offer_environment import run_episode

model = json.loads(Path("models/acceptance_models.json").read_text())
episode = run_episode(
    "population_adaptive",
    model["hierarchical_personalized"],
    ("Food", "Water", "Firewood"),
    ("Firewood", "Water", "Food"),
    lambda offer, features: offer.opponent_payoff >= 16,
    (11, 11, 11),
)
print(episode.agent_payoff, episode.opponent_payoff)
```
