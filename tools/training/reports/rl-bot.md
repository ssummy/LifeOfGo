# Evaluation report: rl-bot

- Model SHA-256: `780186118ad6e9f09c0456056d1ad7677d6ec6d80dd316af43771113b4331c60`
- Training progress: 262 iterations, 14407.344 s
- Board: 19x19, maximum turns 300, seed 1
- Reference machine: AMD Ryzen 7 5800X 8-Core Processor, 16 logical cores, Node v24.20.0, win32 10.0.26300
- Total wall-clock time: 1375.7 s

## Latency

Median 98.01 ms, 95th percentile 109.20 ms, budget 150 ms (600 samples). Within budget.

## Matchups

| Opponent | UCT budget | Games | Wins | Losses | Draws | Win rate | 95% interval | Min bar | Min met | Target bar | Target met | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uct-mcts | 3000 ms | 50 | 46 | 4 | 0 | 92.0% | 81.2% to 96.8% | 25.0% | yes | 40.0% | yes | 1068.5 |
| do-better-bob | - | 100 | 98 | 2 | 0 | 98.0% | 93.0% to 99.4% | 50.0% | yes | 55.0% | yes | 49.4 |
| proliferator | - | 100 | 100 | 0 | 0 | 100.0% | 96.3% to 100.0% | 50.0% | yes | 55.0% | yes | 112.6 |
| evo-bot | - | 100 | 99 | 1 | 0 | 99.0% | 94.6% to 99.8% | - | n/a | - | n/a | 145.1 |

