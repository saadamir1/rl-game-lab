# Personality behavior (held-out n=50, sparse eval)

Training used different rewards; eval uses sparse so apples are comparable.

| Agent | Mean apples | Mean steps | Mean wall dist | Mean body dist | Body death % | Wall % | Timeout % |
|-------|-------------|------------|----------------|----------------|--------------|--------|-----------|
| aggressive | 6.60 | 81.4 | 1.70 | 1.00 | 80 | 14 | 6 |
| safe | 5.32 | 290.8 | 1.79 | 1.00 | 2 | 10 | 88 |
| hunter | 9.46 | 66.7 | 1.85 | 1.00 | 96 | 4 | 0 |
| long_ppo | 21.70 | 167.7 | 1.51 | 1.00 | 76 | 20 | 4 |
