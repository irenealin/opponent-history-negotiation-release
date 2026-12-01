# Milestone 1 — Build the acceptance dataset

The extraction reproduced all **1,172 audited binary decisions** across 1,012 games and 597 distinct responders. All 1,172 records matched the audit on game, response turn, responder global ID, linked offer turn, and label.

## Audit counts

| Event | Count |
| --- | ---: |
| Released games | 1,030 |
| Formal submissions | 1,181 |
| Formal accepts | 1,005 |
| Formal rejects | 167 |
| Walk-aways directly responding to an offer | 9 |
| Walk-aways elsewhere in the dialogue | 16 |

Each formal submission had exactly one linked response. The nine offer-linked walk-aways account for the difference between the number of submissions and the number of binary decisions. The extractor writes all 25 events to a local `walkaways.csv` audit file. Its offer ID is blank when there is no directly preceding opponent offer. The table above gives the aggregate counts for the release.

## Decision table

[acceptance_decisions.csv](acceptance_decisions.csv) contains one row per formal binary response.

| Columns | Meaning |
| --- | --- |
| `game_id`, `response_turn_id`, `responder_global_id`, `offer_turn_id` | ConvoKit conversation, response, released global speaker pseudonym, and exact linked submission identifiers. Retain as keys for joins and auditing. |
| `recipient_food`, `recipient_water`, `recipient_firewood` | Packages allocated to the responder, taken from the submitter's `issue2theyget`. The submitter receives the remaining packages out of three per item. |
| `normalized_payoff` | Recipient's offer value divided by 36, the points available to one player for all packages. Each package is worth 5, 4, or 3 points according to the recipient's high, medium, or low priority in that game. |
| `dialogue_turn_count` | Number of chat utterances from either participant strictly before the response, in reply-chain order. Protocol actions are excluded. |
| `previous_offer_turn_id`, `has_previous_offer`, `normalized_payoff_change` | Most recent formal submission before the linked offer, by either player. Change is current payoff minus previous payoff, both evaluated for the current responder. The ID and change are blank when the flag is 0. |
| `accepted` | Label. 1 for explicit acceptance and 0 for explicit rejection. |

## How the payoff change works

For example, suppose the responder values food at 5 points per package and the new offer gives them two food instead of one. With all other quantities held fixed, the normalized change is (10 − 5) / 36 = +5/36. The label still records the button they clicked.

A previous formal offer exists in 160 rows. The responder authored that earlier offer in 117 rows, so their previous share comes from `issue2youget`. In the remaining 43 rows with a previous offer, their share comes from `issue2theyget`. In 1,012 rows the change is missing.

The feature values use the linked offer, earlier events, and the responder's game-start item ranking. Future utterances, realized outcomes, and post-game satisfaction do not enter the feature calculations. The response supplies the label and linkage metadata.

## Verification

Within each game, the extractor follows the reply chain and requires each binary response to link directly to the other participant's immediately preceding formal submission. It checks response text against the event code, checks local roles against global speaker IDs, and verifies that both submitted shares conserve three packages per item. A separate check walked backward from every response and recomputed the recipient quantities, payoffs, payoff changes, and preceding chat counts directly from the source. The three ConvoKit input hashes matched the existing audit summary.

## Rebuild

Run from the repository root with the sibling audit checkout available.

```sh
python3 build_acceptance_dataset.py ../casino_audit/data/casino-corpus \
  --audit-dir ../casino_audit/output/cross_game
```

Source data and scoring protocol are documented in the [ConvoKit CaSiNo corpus documentation](https://convokit.cornell.edu/documentation/casino-corpus.html) and the [CaSiNo paper](https://aclanthology.org/2021.naacl-main.254/).
