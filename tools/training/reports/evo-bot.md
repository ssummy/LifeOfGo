# Evaluation report: evo-bot

- Model SHA-256: `e91cdb903482b8b4b14b8283b74a1e03a613712bb38e587b1378a4cdfbe564bf`
- Training progress: 98 generations, 14406.515 s
- Board: 19x19, maximum turns 300, seed 1
- Reference machine: AMD Ryzen 7 5800X 8-Core Processor, 16 logical cores, Node v24.20.0, win32 10.0.26300
- Total wall-clock time: 3145.4 s

## Latency

Median 14.66 ms, 95th percentile 19.39 ms, budget 100 ms (600 samples). Within budget.

## Matchups

| Opponent | UCT budget | Games | Wins | Losses | Draws | Win rate | 95% interval | Min bar | Min met | Target bar | Target met | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uct-mcts | 3000 ms | 50 | 12 | 38 | 0 | 24.0% | 14.3% to 37.4% | 10.0% | yes | 25.0% | no | 2992.5 |
| do-better-bob | - | 100 | 96 | 4 | 0 | 96.0% | 90.2% to 98.4% | 40.0% | yes | 50.0% | yes | 73.5 |
| proliferator | - | 100 | 97 | 3 | 0 | 97.0% | 91.5% to 99.0% | 40.0% | yes | 50.0% | yes | 79.3 |

