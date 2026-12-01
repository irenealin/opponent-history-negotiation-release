# Compare chat mappings on paired episodes with a scripted opponent
import csv
import json
from collections import defaultdict
from pathlib import Path

from belief_update import shared_logit
from offer_environment import AGENTS, chat_schedule, run_episode

ROOT = Path(__file__).resolve().parent


def main():
    """Compare both chat-count mappings against the same scripted opponents."""
    model = json.loads((ROOT / "models/acceptance_models.json").read_text())[
        "hierarchical_personalized"
    ]
    with (ROOT / "splits/reference_history_index.csv").open(newline="") as stream:
        index = {r["response_turn_id"]: r["responder_global_id"] for r in csv.DictReader(stream)}
    histories, counts = defaultdict(list), []
    with (ROOT / "acceptance_decisions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            turn = row["response_turn_id"]
            if turn in index:
                counts.append(int(row["dialogue_turn_count"]))
                histories[index[turn]].append((turn, shared_logit(model, row), int(row["accepted"])))
    assert len(counts) == len(index)

    schedules = [chat_schedule(counts, 4, mode) for mode in ("median", "rising")]
    print("Chat schedules:", schedules)
    priorities = ("Food", "Water", "Firewood")
    sample = sorted(histories)[:3]
    print("Reference histories:", sample)
    print("agent,paired_episodes,changed_offer_sequence,median_agreements,rising_agreements,"
          "median_mean_agent_points,rising_mean_agent_points,max_probability_change")
    for agent in AGENTS:
        pairs = [
            [run_episode(agent, model, priorities, opponent, lambda offer, _: offer.opponent_payoff >= threshold,
                         schedule, histories[person]) for schedule in schedules]
            for person in sample
            for opponent in (priorities, priorities[::-1])
            for threshold in (12, 16, 20)
        ]
        changed = sum(tuple(s.offer for s in a.steps) != tuple(s.offer for s in b.steps) for a, b in pairs)
        agreements = [sum(pair[i].steps[-1].accepted for pair in pairs) for i in range(2)]
        mean_points = [round(sum(pair[i].agent_payoff for pair in pairs) / len(pairs), 2) for i in range(2)]
        probability_change = max((
            abs(left.predicted_acceptance - right.predicted_acceptance)
            for a, b in pairs for left, right in zip(a.steps, b.steps) if left.offer == right.offer
        ), default=0)
        print(agent, len(pairs), changed, *agreements, *mean_points,
              round(probability_change, 4), sep=",")


if __name__ == "__main__":
    main()
