# ML

### What challenges

Temporal Data Leakage Risk
Overfitting in Tree-Based Models

### What choices

For our Train/Validation sets, rather than a random split, in order to preserve chronological order, we used `split_vals`
- Training set: First 80% of hourly observations (8,147 rows)
- Validation set: Final 20% of hourly observations (2,037 rows)