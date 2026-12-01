# fit acceptance models using the frozen predictor-training and validation games
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
FEATURES = (
    "normalized_payoff", "dialogue_turn_count", "normalized_payoff_change",
    "has_previous_offer",
)
PRIOR_SDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
OFFSET_SDS = PRIOR_SDS
INTERCEPT_SD = 5.0


def read_csv(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def design(rows, features):
    """Build feature and label arrays, filling missing payoff changes with zero."""
    values = [[float(row[name] or 0) for name in features] for row in rows]
    return np.asarray(values), np.asarray([int(row["accepted"]) for row in rows])


def fit(x, y, person, num_offsets, shared_sd, offset_sd):
    """Fit shared slopes and optional responder offsets by MAP optimization."""
    precision = np.r_[1 / INTERCEPT_SD**2, np.full(x.shape[1] - 1, 1 / shared_sd**2),
                      np.full(num_offsets, 1 / offset_sd**2)]

    def objective(params):
        beta, offsets = params[:x.shape[1]], params[x.shape[1]:]
        logits = x @ beta
        if num_offsets:
            logits += offsets[person] # add personalized offsets for each person
        loss = np.logaddexp(0, (1 - 2 * y) * logits).sum()
        residual = expit(logits) - y
        gradient = x.T @ residual
        if num_offsets:
            gradient = np.r_[gradient, np.bincount(person, weights=residual, minlength=num_offsets)]
        penalty_gradient = precision * params # pulls params toward zero, strength depends on prior SDs  
        return loss + 0.5 * (params @ penalty_gradient), gradient + penalty_gradient

    result = minimize(objective, np.zeros(len(precision)), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 2000})
    if not result.success or np.max(np.abs(result.jac)) > 1e-4:
        raise RuntimeError(f"MAP optimization failed: {result.message}")
    return np.split(result.x, [x.shape[1]])


def main():
    """Fit the predictor models and choose priors by eligible validation log loss."""
    assignments = {r["game_id"]: r["partition"] for r in read_csv("splits/game_assignments.csv")}
    index = {(r["responder_global_id"], r["response_turn_id"])
             for r in read_csv("splits/reference_history_index.csv")}
    people = {speaker: i for i, speaker in enumerate(sorted({speaker for speaker, _ in index}))}
    train, validation = [], []
    for row in read_csv("acceptance_decisions.csv"):
        partition = assignments[row["game_id"]]
        if partition == "predictor_train":
            train.append(row)
        elif partition == "validation" and row["responder_global_id"] in people:
            validation.append(row)
    if {(r["responder_global_id"], r["response_turn_id"]) for r in train} != index:
        raise ValueError("Predictor-training rows differ from the frozen history index")

    train_ids = np.array([people[r["responder_global_id"]] for r in train])
    val_ids = np.array([people[r["responder_global_id"]] for r in validation])
    y_val = np.array([int(r["accepted"]) for r in validation])
    rate = np.mean([int(r["accepted"]) for r in train])
    baseline_loss = -np.mean(np.where(y_val, np.log(rate), np.log1p(-rate)))
    models = {"constant": {"probability": float(rate)}}
    results = {
        "training_decisions": len(train), "validation_decisions": len(validation),
        "validation_accepts": int(y_val.sum()), "validation_rejects": int(len(y_val) - y_val.sum()),
        "validation_log_loss": {"constant": float(baseline_loss)}, "prior_trials": {},
    }

    for name in ("value_only", "pooled_contextual", "hierarchical_personalized"):
        features = FEATURES[:1] if name == "value_only" else FEATURES
        x, y = design(train, features)
        x_val, _ = design(validation, features)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        if np.any(scale == 0):
            raise ValueError("Constant feature in predictor training")
        x = np.c_[np.ones(len(x)), (x - mean) / scale]
        x_val = np.c_[np.ones(len(x_val)), (x_val - mean) / scale]
        personalized = name == "hierarchical_personalized"
        best_loss = np.inf
        trials = results["prior_trials"][name] = []
        for shared_sd in PRIOR_SDS:
            for offset_sd in OFFSET_SDS if personalized else (None,):
                beta, offsets = fit(x, y, train_ids, len(people) if personalized else 0,
                                    shared_sd, offset_sd if personalized else 1)
                logits = x_val @ beta
                if personalized:
                    logits += offsets[val_ids]
                loss = float(np.logaddexp(0, (1 - 2 * y_val) * logits).mean())
                priors = {"intercept_sd": INTERCEPT_SD, "shared_sd": shared_sd, "offset_sd": offset_sd}
                trials.append({"priors": priors, "log_loss": loss})
                if loss < best_loss:
                    best_loss = loss
                    models[name] = {
                        "features": features, "mean": mean.tolist(), "scale": scale.tolist(),
                        "intercept": float(beta[0]), "coefficients": beta[1:].tolist(),
                        "priors": priors,
                        "offsets": dict(zip(people, offsets.tolist())) if personalized else {},
                    }
        results["validation_log_loss"][name] = best_loss

    output = ROOT / "models"
    output.mkdir(exist_ok=True)
    for filename, data in (("acceptance_models.json", models), ("validation_results.json", results)):
        (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results["validation_log_loss"], indent=2))


if __name__ == "__main__":
    main()
