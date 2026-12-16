import random
import numpy
import math
import cmath
from sklearn import svm
from sklearn.model_selection import cross_val_score, KFold
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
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

def WOA(X_train, X_test, y_train, y_test, SearchAgents_no, Max_iter, lb, ub, dim, ii):
    print("WOA Working")
    # dim=30
    # SearchAgents_no=50
    # lb=-100
    # ub=100
    # Max_iter=500
    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    # initialize position vector and score for the leader
    Leader_pos = numpy.zeros(dim)
    Leader_score = float("inf")  # change this to -inf for maximization problems
    # Initialize the positions of search agents
    Positions = numpy.zeros((SearchAgents_no, dim))
    Convergence_curve=numpy.zeros(Max_iter)
    for i in range(dim):
        Positions[:, i] = (numpy.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i])
    #convergence_curve = numpy.zeros(Max_iter)
    #print('WOA is optimizing  "' + objf.__name__ + '"')
    t = 0  # Loop counter
    iterations = []
    accuracy = []
    fitness_values = []
    position_values = []
    Conv_curve = np.zeros(Max_iter)
    # Main loop
    while t < Max_iter:
        for i in range(0, SearchAgents_no):
            # Return back the search agents that go beyond the boundaries of the search space
            # Positions[i,:]=checkBounds(Positions[i,:],lb,ub)
            for j in range(dim):
                Positions[i, j] = numpy.clip(Positions[i, j], lb[j], ub[j])
            # Calculate objective function for each search agent
            fitness = evaluate_svr(Positions[i, :], X_train, y_train, X_test, y_test)
            # Update the leader
            if fitness < Leader_score:  # Change this to > for maximization problem
                Leader_score = fitness
                # Update alpha
                Leader_pos = Positions[i, :].copy()  # copy current whale position into the leader position
        a = 2 - t * ((2) / Max_iter)
        # a decreases linearly fron 2 to 0 in Eq. (2.3)
        # a2 linearly decreases from -1 to -2 to calculate t in Eq. (3.12)
        a2 = -1 + t * ((-1) / Max_iter)
        # Update the Position of search agents
        for i in range(0, SearchAgents_no):
            r1 = random.random()  # r1 is a random number in [0,1]
            r2 = random.random()  # r2 is a random number in [0,1]
            A = 2 * a * r1 - a  # Eq. (2.3) in the paper
            C = 2 * r2  # Eq. (2.4) in the paper
            b = 1
            l = (a2 - 1) * random.random() + 1  #  parameters in Eq. (2.5)
            p = random.random()  # p in Eq. (2.6)
            for j in range(0, dim):
                if p < 0.5:
                    if abs(A) >= 1:
                        rand_leader_index = math.floor(SearchAgents_no * random.random())
                        X_rand = Positions[rand_leader_index, :]
                        D_X_rand = abs(C * X_rand[j] - Positions[i, j])
                        
                        Positions[i, j] = X_rand[j] - A * D_X_rand
                    elif abs(A) < 1:
                        D_Leader = abs(C * Leader_pos[j] - Positions[i, j])
                        Positions[i, j] = Leader_pos[j] - A * D_Leader
                elif p >= 0.5:
                    distance2Leader = abs(Leader_pos[j] - Positions[i, j])
                    # Eq. (2.5)
                    Positions[i, j] = (distance2Leader * math.exp(b * l) * math.cos(l * 2 * math.pi)+ Leader_pos[j])
        
        t = t + 1
        Conv_curve[t - 1] = Leader_score
        iterations.append(t)
        accuracy.append(1.0 / (1.0 + Leader_score))
        fitness_values.append(Leader_score)
    dfc = pd.DataFrame(fitness_values)
    dfc.to_excel(f"{ii}_WOA_Fit.xlsx", index=False, header=False)
    position_values.append(Leader_pos)
    dfc = pd.DataFrame(position_values)
    dfc.to_excel(f"{ii}_WOA_Pos.xlsx", index=False, header=False)
    best_C=Leader_pos[0]
    best_gamma=Leader_pos[1]
    best_epsilon=Leader_pos[2]
    return best_C,best_gamma,best_epsilon,iterations,Conv_curve,Leader_score