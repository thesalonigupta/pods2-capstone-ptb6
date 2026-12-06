# Data

The four CSV files are course material and are **not committed** (see `.gitignore`).
Download them from the course site / the shared project folder and place them here:

```
data/PTB_VI_Players.csv    # 12,000 x 42  launch measures + grand_depart (2,400 blank)   -> Q1, Q2, Q3, Q4
data/PTB_VI_Weekly.csv     # 96,000 x 21  8 weekly rows per player                        -> Q3, Q4
data/PTB_VI_Outcomes.csv   # 12,000 x 4   eligible, churn, monetization                   -> Q3, Q4
data/PTB_VI_League.csv     # 12,000 x 41  28-day reunion league measures                  -> Q5 ONLY
```

Rules from the spec: keep `player_id`, `grand_depart`, `churn`, `monetization` out of predictors; keep league data out of Q1-Q4.
