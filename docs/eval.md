# Eval

### Protocol

To evaluate our regression models we used two main metrics.
RMSE (Root Mean Squared Error) measures the average prediction error. A lower RMSE indicates better performance.
R² score measures how much of the variance in active_power is explained by the model. A score closer to 1 indicates better performance.
Also, we evaluated each model on both the training and validation sets to compare their performance and identify if there is overfitting.

### Results

We compared five regression models: Linear Regression, Decision Tree, Random Forest, XGBoost and CatBoost.
Linear Regression
RMSE on train set: 0.3803
RMSE on valid set: 0.5951
R^2 on train set:  0.4766
R^2 on valid set:  -0.5071

Decision Tree
RMSE on train set: 0.2621
RMSE on valid set: 0.4626
R^2 on train set:  0.7514
R^2 on valid set:  0.0892

Random Forest
RMSE on train set: 0.1841
RMSE on valid set: 0.3692
R^2 on train set:  0.8774
R^2 on valid set:  0.4199
R^2 on oob set:    0.6237

XGBoost
RMSE on train set: 0.2468
RMSE on valid set: 0.3723
R^2 on train set:  0.7796
R^2 on valid set:  0.4101

CatBoost
RMSE on train set: 0.3042
RMSE on valid set: 0.3752
R^2 on train set:  0.6652
R^2 on valid set:  0.4009


### Interpretation

Random Forest got the best validation results with an RMSE of 0.3692 and an R² score of 0.4199.
XGBoost and CatBoost obtained similar results with a validation R² scores of 0.4101 and 0.4009 respectively.
Linear Regression got bad performance with a negative R² score on the validation set.
We also observed a difference between training and validation scores especially for Random Forest. Its training R² was 0.8774, compared to 0.4199 on validation, which show a lot of overfitting.

Even if the results are not particularly high, they are more realistic than our initial results (without the supression of the the variables), which were close to 0.98. The three missing variables were strongly related to our target variable and could make the prediction really easy.

### Conclusion

Based on our validation results, Random Forest was selected as the best performing model among the five tested.
However, its R² score of approximately 0.42 shows that a significant part of the variability in energy consumption remains unexplained.

Further improvements could be added through additional relevant variables and hyperparameter optimization.

