# How the games were split

Each of the **1,030 games** belongs to one split, so both players’ decisions stay together. The main human test includes responders with at least one decision in predictor training. That left **99 decisions from 66 responders across 78 games**.

## Files

- [Game assignments](game_assignments.csv) gives one partition per game, including games without binary decisions.
- [Coverage](coverage.csv) gives counts for each full partition and its eligible subset.
- [Reference history index](reference_history_index.csv) lists the predictor-training responses available for each responder.

## Coverage

| Partition | Assigned games | All responders | All accepts | All rejects | Eligible responders | Eligible accepts | Eligible rejects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Predictor training | 515 | 367 | 505 | 88 | 367 | 505 | 88 |
| Validation | 155 | 137 | 148 | 19 | 61 | 73 | 10 |
| Simulator training | 206 | 183 | 202 | 25 | 80 | 97 | 13 |
| Final test | 154 | 143 | 150 | 35 | 66 | 75 | 24 |

## How to join the data

1. Join decisions to the assignment on `game_id`. Both players' rows inherit the same partition.
2. For the main test, select `final_test` rows whose `responder_global_id` appears in the history index. Check each responder separately, even when both people played in the same game.
3. To retrieve that responder's history, join the index to the decision table on `responder_global_id` and `response_turn_id`.

For example, a responder with one predictor-training response, one validation response, and two final-test responses contributes one history response and two main-test responses. The simulator training counts cover the entire simulator partition.

## Assignment and freeze

Games were sorted by numeric ConvoKit game ID, shuffled in Python with seed 329, and divided into four consecutive blocks in the order shown above. The validation and final-test targets were each 15%, or 154.5 games. Validation received 155 games and final test received 154. Both eligible sets contained accepts and rejects, and the first assignment was frozen before model fitting. These counts describe coverage. Statistical power also depends on how variable the outcomes are.

Use the saved assignment as the source of truth. Its SHA-256 is `b954183b2d33ae1dacad226f93c16511646e50b156b3bd3496a92a0d75c768a1`. The [input decision table](../acceptance_decisions.csv) has SHA-256 `fff42c1c4d8fc14ff33d2d36707342b8c81cfc147c71632fb312482cffd1a790`.

## Reference history boundary

All 593 indexed responses were checked against the game assignments and come from predictor training. Each reference history is a collection of responses from the same person. CaSiNo’s released IDs do not establish the chronological order of that person’s games.