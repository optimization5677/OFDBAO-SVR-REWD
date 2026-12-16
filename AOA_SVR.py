import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn import svm
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

def evaluate_svr(params, X_train, y_train, X_test, y_test, verbose=False):
    """Evaluate the SVR model with given parameters [C, gamma, epsilon].
    Returns normalized RMSE (fitness) — lower is better."""
    C = abs(params[0])
    gamma = abs(params[1])
    epsilon = abs(params[2])
    try:
        # Define model
        model = Pipeline([('scaler', StandardScaler()),('svr', svm.SVR(kernel='rbf', C=C, gamma=gamma, epsilon=epsilon))])
        
        cv = TimeSeriesSplit(n_splits=5)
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

# AOA Algorithm
def AOA(X_train, X_test, y_train, y_test, N, M_Iter, LB, UB, Dim, ii):
    print("AOA Working")
    # Initialization
    X = np.zeros((N, Dim))
    for i in range(Dim):
        X[:, i] = (np.random.uniform(0, 1, N) * (UB[i] - LB[i]) + LB[i])
    Best_P = np.zeros(Dim)
    Best_FF = float('inf')
    Conv_curve = np.zeros(M_Iter)
    Ffun = np.array([evaluate_svr(ind, X_train, y_train, X_test, y_test) for ind in X])
    # Find the initial best solution
    for i in range(N):
        if Ffun[i] < Best_FF:
            Best_FF = Ffun[i]
            Best_P = X[i, :].copy()
    # Parameters for the AOA algorithm
    iterations = []
    accuracy = []
    fitness_values = []
    position_values = []
    Alpha = 5
    Mu = 0.499
    MOP_Max = 1
    MOP_Min = 0.2
    C_Iter = 1

    # Main optimization loop
    while C_Iter <= M_Iter:
        # Calculate MOP and MOA
        MOP = 1 - ((C_Iter ** (1 / Alpha)) / (M_Iter ** (1 / Alpha)))
        MOA = MOP_Min + C_Iter * ((MOP_Max - MOP_Min) / M_Iter)
        
        # Update positions
        for i in range(N):
            for j in range(Dim):
                r1 = np.random.rand()
                if r1 > MOA:
                    r2 = np.random.rand()
                    if r2 > 0.5:
                        X[i, j] = Best_P[j] / (MOP + 1e-10) * ((UB[j] - LB[j]) * Mu + LB[j])
                    else:
                        X[i, j] = Best_P[j] * MOP * ((UB[j] - LB[j]) * Mu + LB[j])
                else:
                    r3 = np.random.rand()
                    if r3 > 0.5:
                        X[i, j] = Best_P[j] - MOP * ((UB[j] - LB[j]) * Mu + LB[j])
                    else:
                        X[i, j] = Best_P[j] + MOP * ((UB[j] - LB[j]) * Mu + LB[j])

                if X[i, j] < LB[j]:
                    X[i, j] = LB[j] + np.random.rand() * (UB[j] - LB[j]) * 0.05
                elif X[i, j] > UB[j]:
                    X[i, j] = UB[j] - np.random.rand() * (UB[j] - LB[j]) * 0.05
            
            # Evaluate fitness of the new solution
            fitness = evaluate_svr(X[i, :], X_train, y_train, X_test, y_test)
            if fitness < Best_FF:
                Best_FF = fitness
                Best_P = X[i, :].copy()
        # Update convergence curve
        Conv_curve[C_Iter - 1] = Best_FF
        iterations.append(C_Iter)
        accuracy.append(1.0 / (1.0 + Best_FF))
        fitness_values.append(Best_FF)
        C_Iter += 1
    dfc = pd.DataFrame(fitness_values)
    dfc.to_excel(f"{ii}_AOA_Fit.xlsx", index=False, header=False)
    position_values.append(Best_P)
    dfc = pd.DataFrame(position_values)
    dfc.to_excel(f"{ii}_AOA_Pos.xlsx", index=False, header=False)
    best_C=Best_P[0]
    best_gamma=Best_P[1]
    best_epsilon=Best_P[2]
    return best_C, best_gamma,best_epsilon,iterations,Conv_curve, Best_FF