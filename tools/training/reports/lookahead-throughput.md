# Lookahead throughput benchmark

Device: cuda (NVIDIA GeForce GTX 1660). Network: AfterstateValueNet 2 blocks x 16 channels, hidden 32. Start: opening library positions (plies [20, 120]), 30 plies advanced per cell, mean engine turn during the timed plies in the table cells [76, 82]. Candidate radius 2; pass is an extra candidate.

| B | K | plies/s | afterstates/s | evaluated/s | engine s/step | inference s/step | engine share | peak VRAM MiB | games/4h @150 | games/4h @241 |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 16 | 336.8 | 5679 | 5464 | 0.0698 | 0.0041 | 94% | 66 | 32335 | 20126 |
| 32 | 32 | 233.0 | 7565 | 7391 | 0.0996 | 0.0071 | 93% | 117 | 22365 | 13920 |
| 32 | 48 | 205.5 | 9826 | 9664 | 0.1184 | 0.0106 | 92% | 172 | 19728 | 12279 |
| 64 | 16 | 440.4 | 7419 | 7142 | 0.1088 | 0.0073 | 94% | 118 | 42283 | 26317 |
| 64 | 32 | 273.1 | 8923 | 8729 | 0.1759 | 0.0137 | 93% | 229 | 26221 | 16320 |
| 64 | 48 | 203.4 | 9748 | 9592 | 0.2383 | 0.0202 | 92% | 334 | 19523 | 12152 |
| 128 | 16 | 482.6 | 8130 | 7830 | 0.1901 | 0.0132 | 94% | 230 | 46327 | 28834 |
| 128 | 32 | 279.5 | 9143 | 8961 | 0.3534 | 0.0275 | 93% | 449 | 26837 | 16703 |
| 128 | 48 | 195.4 | 9405 | 9269 | 0.5296 | 0.0421 | 93% | 661 | 18763 | 11678 |

Throughput_Gate: at (B=64, K=16) estimated 42283 games per 4 h at 150 plies (minimum 2000): **PASS**.
Largest passing cell (by B x K, ties by K): {'B': 128, 'K': 48}.
Passing cells at 150 plies: [{'B': 32, 'K': 16}, {'B': 32, 'K': 32}, {'B': 32, 'K': 48}, {'B': 64, 'K': 16}, {'B': 64, 'K': 32}, {'B': 64, 'K': 48}, {'B': 128, 'K': 16}, {'B': 128, 'K': 32}, {'B': 128, 'K': 48}].
