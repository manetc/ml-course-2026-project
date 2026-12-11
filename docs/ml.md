# ML

### What challenges

Temporal Data Leakage Risk. Since our dataset contains hourly observations, using a random split could mix past and future observations between the training and validation set
Overfitting in Tree-Based Models. Tree-based models, such as Random Forest, XGBoost and CatBoost, can capture complex patterns but may also overfit the training data.

### What choices

For our Train/Validation sets, rather than a random split, in order to preserve chronological order, we used `split_vals`
- Training set: First 80% of hourly observations (8,147 rows)
- Validation set: Final 20% of hourly observations (2,037 rows)

We also trained and compared five different regression models: Linear Regression, Decision Tree, Random Forest, XGBoost and CatBoost. This allowed us to compare simpler models with more complex ones and identify which performed best on the validation set.