# extract formal CaSiNo decisions from the ConvoKit release
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ITEMS = ("Food", "Water", "Firewood")
WEIGHTS = {"High": 5, "Medium": 4, "Low": 3}
MAX_POINTS = 3 * sum(WEIGHTS.values())
LABELS = {"Accept-Deal": 1, "Reject-Deal": 0}
WALKAWAY_COLUMNS = ("game_id", "response_turn_id", "responder_global_id", "offer_turn_id")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def ordered_turns(turns, game_id):
    """Yield a game in reply-chain order and verify it has one connected path."""
    successors = {turn["reply-to"]: turn for turn in turns}
    require(len(successors) == len(turns), (game_id, "branched reply chain"))
    require(successors.get(None, {}).get("id") == game_id, (game_id, "invalid root"))
    reply_to = None
    while reply_to in successors:
        turn = successors.pop(reply_to)
        yield turn
        reply_to = turn["id"]
    require(not successors, (game_id, "disconnected reply chain"))


def allocation(offer):
    """Read both shares from a formal submission and check item conservation."""
    meta = offer["meta"]
    quantities = {}
    for field in ("issue2youget", "issue2theyget"):
        raw = meta[field]
        require(set(raw) == set(ITEMS), (offer["id"], field))
        require(all(str(value) in ("0", "1", "2", "3") for value in raw.values()),
                (offer["id"], field, "invalid quantities"))
        quantities[field] = {item: int(raw[item]) for item in ITEMS}
    proposer, recipient = quantities["issue2youget"], quantities["issue2theyget"]
    require(all(proposer[item] + recipient[item] == 3 for item in ITEMS), offer["id"])
    return proposer, recipient


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build(corpus):
    """Extract binary decisions, walk-aways, and audit counts from an unpacked corpus."""
    conversations = json.loads((corpus / "conversations.json").read_text())
    speakers = json.loads((corpus / "speakers.json").read_text())
    groups = defaultdict(list)
    seen_ids = set()
    with (corpus / "utterances.jsonl").open() as stream:
        for line in stream:
            turn = json.loads(line)
            require(turn["id"] not in seen_ids, (turn["id"], "duplicate turn ID"))
            seen_ids.add(turn["id"])
            groups[turn["conversation_id"]].append(turn)
    require(groups.keys() == conversations.keys(), "conversation coverage mismatch")

    rows, walkaways = [], []
    counts = Counter(games=len(conversations))
    for game_id in sorted(conversations, key=lambda key: conversations[key]["meta"]["dialogue_id"]):
        game = conversations[game_id]["meta"]
        weights = {}
        for role, info in game["participant_info"].items():
            ranking = info["value2issue"]
            require(ranking.keys() == WEIGHTS.keys() and set(ranking.values()) == set(ITEMS),
                    (game_id, role, "invalid ranking"))
            weights[role] = {item: WEIGHTS[rank] for rank, item in ranking.items()}

        role_ids = {}
        chat_count = 0
        latest_offer = previous_offer = prior_turn = None
        for turn in ordered_turns(groups[game_id], game_id):
            meta, speaker, event = turn["meta"], turn["speaker"], turn["text"]
            role = meta["speaker_internal_id"]
            require(role in weights and role_ids.setdefault(role, speaker) == speaker
                    and speaker == meta["speaker_id"] == speakers[speaker]["meta"]["speaker_id"]
                    and meta["dialogue_id"] == game["dialogue_id"], turn["id"])

            if event == "Submit-Deal":
                proposer, recipient = allocation(turn)
                previous_offer = latest_offer
                latest_offer = (turn, proposer, recipient)
                counts["offers"] += 1
            elif event in LABELS or event == "Walk-Away":
                linked = (latest_offer is not None and latest_offer[0] is prior_turn
                          and turn["reply-to"] == prior_turn["id"]
                          and prior_turn["speaker"] != speaker)
                record = dict(game_id=game_id, response_turn_id=turn["id"],
                              responder_global_id=speaker,
                              offer_turn_id=prior_turn["id"] if linked else None)
                if event == "Walk-Away":
                    walkaways.append(record)
                else:
                    require(linked and meta.get("data") == event.lower().replace("-", "_"),
                            (turn["id"], "invalid binary response"))
                    recipient = latest_offer[2]
                    points = sum(weights[role][item] * recipient[item] for item in ITEMS)
                    delta = None
                    if previous_offer is not None:
                        offer_turn, proposer_share, recipient_share = previous_offer
                        share = proposer_share if offer_turn["speaker"] == speaker else recipient_share
                        prior_points = sum(weights[role][item] * share[item] for item in ITEMS)
                        delta = (points - prior_points) / MAX_POINTS
                    rows.append({
                        **record,
                        "dialogue_turn_count": chat_count,
                        **{f"recipient_{item.lower()}": recipient[item] for item in ITEMS},
                        "normalized_payoff": points / MAX_POINTS,
                        "previous_offer_turn_id": previous_offer[0]["id"] if previous_offer else None,
                        "has_previous_offer": int(previous_offer is not None),
                        "normalized_payoff_change": delta,
                        "accepted": LABELS[event],
                    })
                    counts[event] += 1
            else:
                require(meta.get("data") not in {"accept_deal", "reject_deal", "walk_away"},
                        (turn["id"], "unexpected protocol text"))
                chat_count += 1
            prior_turn = turn
        require(len(role_ids) == len(set(role_ids.values())) == 2, (game_id, "invalid participants"))
    counts["binary_decisions"] = len(rows)
    counts["walkaways"] = len(walkaways)
    counts["walkaways_linked_to_offer"] = sum(row["offer_turn_id"] is not None for row in walkaways)
    counts["decisions_with_previous_offer"] = sum(row["has_previous_offer"] for row in rows)
    require(len({row["offer_turn_id"] for row in rows + walkaways if row["offer_turn_id"]})
            == counts["offers"] == len(rows) + counts["walkaways_linked_to_offer"],
            "each submitted offer must have exactly one response")
    return rows, walkaways, counts


def verify_audit(rows, walkaways, audit):
    """Compare extracted events with an optional independent audit manifest."""
    decisions = json.loads((audit / "decision_events.json").read_text())
    expected = {(row["conversation_id"], row["turn_id"], row["global_actor_id"],
                 row["offer_turn_id"], int(row["decision"] == "accept"))
                for row in decisions if row["usable"]}
    actual = {tuple(row[column] for column in (*WALKAWAY_COLUMNS, "accepted")) for row in rows}
    require(len(rows) == len(actual) == len(expected) and actual == expected,
            "binary response keys, offer links, or labels differ from audit")
    audited_walkaways = json.loads((audit / "walkaway_events.json").read_text())
    expected = {(row["conversation_id"], row["turn_id"], row["global_actor_id"],
                 row["following_opponent_offer"]) for row in audited_walkaways}
    actual = {(row["game_id"], row["response_turn_id"], row["responder_global_id"],
               row["offer_turn_id"] is not None) for row in walkaways}
    require(len(walkaways) == len(actual) == len(expected) and actual == expected,
            "walk-away events differ from audit")


def main():
    """Build the decision and walk-away tables from the supplied corpus directory."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("corpus", type=Path, help="Extracted ConvoKit casino-corpus directory")
    parser.add_argument("--audit-dir", type=Path, help="Optional cross_game audit manifest directory")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    rows, walkaways, counts = build(args.corpus)
    if args.audit_dir:
        verify_audit(rows, walkaways, args.audit_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "acceptance_decisions.csv", rows[0].keys(), rows)
    write_csv(args.output_dir / "walkaways.csv", WALKAWAY_COLUMNS, walkaways)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
