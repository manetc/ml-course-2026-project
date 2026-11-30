import math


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