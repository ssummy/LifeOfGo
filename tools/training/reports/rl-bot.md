# Evaluation report: rl-bot

- Model SHA-256: `9330b506b9ac4fb9fe047ad5bf5b89f69f43d3dddb864fce174320c44606115f`
- Training progress: 100 iterations, 4323.625 s
- Board: 19x19, maximum turns 300, seed 1
- Reference machine: AMD Ryzen 7 5800X 8-Core Processor, 16 logical cores, Node v24.20.0, win32 10.0.26300
- Total wall-clock time: 4736.6 s

## Latency

Median 18.35 ms, 95th percentile 19.98 ms, budget 100 ms (600 samples). Within budget.

## Matchups

| Opponent | UCT budget | Games | Wins | Losses | Draws | Win rate | 95% interval | Min bar | Min met | Target bar | Target met | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uct-mcts | 3000 ms | 50 | 0 | 50 | 0 | 0.0% | 0.0% to 7.1% | 25.0% | no | 40.0% | no | 4502.2 |
| do-better-bob | - | 100 | 35 | 65 | 0 | 35.0% | 26.4% to 44.7% | 50.0% | no | 55.0% | no | 33.7 |
| proliferator | - | 100 | 30 | 70 | 0 | 30.0% | 21.9% to 39.6% | 50.0% | no | 55.0% | no | 43.7 |
| evo-bot | - | 100 | 0 | 100 | 0 | 0.0% | 0.0% to 3.7% | - | n/a | - | n/a | 157.0 |

## Missed minimum bars

- uct-mcts@3000: win rate 0.0% (95% interval 0.0% to 7.1%, 50 games), minimum bar 25.0%
- do-better-bob: win rate 35.0% (95% interval 26.4% to 44.7%, 100 games), minimum bar 50.0%
- proliferator: win rate 30.0% (95% interval 21.9% to 39.6%, 100 games), minimum bar 50.0%

