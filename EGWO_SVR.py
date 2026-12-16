import pandas as pd
import numpy as np
from sklearn import svm
import random
from sklearn.model_selection import TimeSeriesSplit
import math
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def evaluate_svr(params, X_train, y_train, X_test, y_test, verbose=False):
    """Evaluate the SVR model with given parameters [C, gamma, epsilon].
    Returns normalized RMSE (fitness) — lower is better."""
    C = abs(params[0])
    gamma = abs(params[1])
    epsilon = abs(params[2])
    try:
        # Define model
        model = Pipeline([('scaler', StandardScaler()),('svr', svm.SVR(kernel='rbf', C=C, gamma=gamma, epsilon=epsilon))])
        
        cv = TimeSeriesSplit(n_splits=3)
        # Cross-validation MSE (negative values returned by sklearn)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
        rmse = np.sqrt(-scores.mean())
        # based on range of target variable
        y_range = np.max(y_train) - np.min(y_train)
        if y_range > 0:
            norm_rmse = rmse / y_range
        else:
            norm_rmse = rmse  # fallback in case of constant data
        # Optional progress printing
        if verbose:
            print(f"C={C:.3f}, gamma={gamma:.6f}, epsilon={epsilon:.4f}, RMSE={rmse:.6f}, NormRMSE={norm_rmse:.6f}")
        return norm_rmse  # lower fitness = better model
    except Exception as e:
        if verbose:
            print(f"Error evaluating SVR: {e}")
        return float("inf")  # Penalize invalid parameter sets
def EGWO(X_train, X_test, y_train, y_test, SearchAgents_no, Max_iter, lb, ub, dim, ii):#pop, iter, lb, ub):
    print("EGWO Working")
    # Step 1. Initialization
    pos = []  # the position of wolves
    score = []  # the score of wolves
    iter_best = []  # the best-so-far score of each iteration
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    for _ in range(SearchAgents_no):
        temp_pos = [random.uniform(lb[i], ub[i]) for i in range(dim)]
        pos.append(temp_pos)
        fitness = evaluate_svr(temp_pos, X_train, y_train, X_test, y_test)
        score.append(fitness)
    iterations = []
    accuracy = []
    Conv_curve = np.zeros(Max_iter)
    fitness_values = []
    position_values = []
    sorted_score = sorted(score)
    alpha_score = sorted_score[0]  # the score of the alpha wolf
    beta_score = sorted_score[1]  # the score of the beta wolf
    delta_score = sorted_score[2]  # the score of the delta wolf
    alpha_pos = pos[score.index(alpha_score)].copy()  # the position of the alpha wolf
    beta_pos = pos[score.index(beta_score)].copy()  # the position of the beta wolf
    delta_pos = pos[score.index(delta_score)].copy()  # the position of the delta wolf
    gbest = alpha_score  # the global best score
    gbest_pos = alpha_pos.copy()  # the global best position
    con_iter = 0

    # Step 2. The main loop
    for t in range(Max_iter):

        # Step 2.1. Update the prey
        temp_weight = [random.uniform(1, 3) for _ in range(3)]
        temp_weight = sorted(temp_weight, reverse=True)
        sum_weight = sum(temp_weight)
        omega = [temp_weight[i] / sum_weight for i in range(3)]
        std = math.exp(-100 * (t + 1) / Max_iter)  # the standard deviation of the simulated stochastic error
        prey_pos = [omega[0] * alpha_pos[i] + omega[1] * beta_pos[i] + omega[2] * delta_pos[i] + random.normalvariate(0, std) for i in range(dim)] 

        # Step 2.2. Update the position of all wolves
        for i in range(SearchAgents_no):
            for j in range(dim):
                y = prey_pos[j] - random.uniform(-2, 2) * abs(prey_pos[j] - pos[i][j])
                if y > ub[j]:
                    pos[i][j] = pos[i][j] + random.random() * (ub[j] - pos[i][j])
                elif y < lb[j]:
                    pos[i][j] = pos[i][j] + random.random() * (lb[j] - pos[i][j])
                else:
                    pos[i][j] = y
            
            # Step 2.3. Update alpha, beta, and delta wolves
            score[i] = evaluate_svr(pos[i], X_train, y_train, X_test, y_test)
            if score[i] < alpha_score:
                alpha_score = score[i]
                alpha_pos = pos[i].copy()
            elif score[i] < beta_score:
                beta_score = score[i]
                beta_pos = pos[i].copy()
            elif score[i] < delta_score:
                delta_score = score[i]
                delta_pos = pos[i].copy()

            # Step 2.4. Update the global best
            if score[i] < gbest:
                gbest = score[i]
                gbest_pos = pos[i].copy()
                con_iter = t + 1
        iter_best.append(gbest)
        
        # Update convergence curve
        iterations.append(t)
        accuracy.append(1.0 / (1.0 + gbest))
        fitness_values.append(gbest)
    dfc = pd.DataFrame(fitness_values)
    dfc.to_excel(f"{ii}_EGWO_Fit.xlsx", index=False, header=False)
    position_values.append(gbest_pos)
    dfc = pd.DataFrame(position_values)
    dfc.to_excel(f"{ii}_EGWO_Pos.xlsx", index=False, header=False)
    best_C=gbest_pos[0]
    best_gamma=gbest_pos[1]
    best_epsilon=gbest_pos[2]
    return best_C, best_gamma,best_epsilon,iterations,Conv_curve,gbest