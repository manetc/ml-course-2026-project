import math
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn import metrics


def rmse(y_true, y_pred): 
    return math.sqrt(((y_true - y_pred)**2).mean())

def print_score(m, X_train, y_train, X_valid, y_valid):
    train_preds = m.predict(X_train)
    valid_preds = m.predict(X_valid)
    
    print('RMSE on train set: {:.4f}'.format(rmse(y_train, train_preds)))
    print('RMSE on valid set: {:.4f}'.format(rmse(y_valid, valid_preds)))
    print('R^2 on train set:  {:.4f}'.format(m.score(X_train, y_train)))
    print('R^2 on valid set:  {:.4f}'.format(m.score(X_valid, y_valid)))
    if hasattr(m, 'oob_score_'): 
        print('R^2 on oob set:    {:.4f}'.format(m.oob_score_))


def regression_perf(regressor, x_train, x_valid, y_train, y_valid, plot=True):
    """
    Evaluate the performance of a regression model.

    Parameters
    ----------
    regressor: sklearn.base.BaseEstimator. A trained scikit-learn regressor.
    x_train: pd.DataFrame. Table containing features used for training.
    x_valid: pd.DataFrame. Table containing features used for validation.
    y_train: array-like. List of true target variable values for training.
    y_valid: array-like. List of true target variable values for validation.
    plot: boolean. Whether to show a scatter plot of truth versus predictions.
    """
    y_pred_train = regressor.predict(x_train)
    y_pred_valid = regressor.predict(x_valid)
    rmse_train = metrics.root_mean_squared_error(y_train, y_pred_train)
    rmse_valid = metrics.root_mean_squared_error(y_valid, y_pred_valid)
    r2_train = metrics.r2_score(y_train, y_pred_train)
    r2_valid = metrics.r2_score(y_valid, y_pred_valid)
    print("RMSE on training set : {:.3f}".format(rmse_train))
    print("RMSE on validation set : {:.3f}".format(rmse_valid))
    print("R^2 on training set : {:.3f}".format(r2_train))
    print("R^2 on validation set : {:.3f}".format(r2_valid))

    if plot:
        sns.regplot(x=y_valid, y=y_pred_valid, scatter_kws={"s": 1, "alpha": 0.7})
        plt.xlabel("true target variable")
        plt.ylabel("predicted target variable")
        plt.title("Regressor prediction vs truth on validation set")
        plt.show()
    return