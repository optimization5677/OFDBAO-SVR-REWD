import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore", message="invalid value encountered in true_divide", category=RuntimeWarning)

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

def SpaceBound(X, Up, Low):
    X = np.where(X > Up, np.random.rand(*X.shape) * (np.array(Up) - np.array(Low)) + np.array(Low), X)
    X = np.where(X < Low, np.random.rand(*X.shape) * (np.array(Up) - np.array(Low)) + np.array(Low), X)
    return X

def dFDB(population, fitness, maxIter, iter):
    # Find the index of the individual with the minimum fitness
    bestIndex = np.argmin(fitness)
    #best will store the position of the best agent in each dimension
    best = population[bestIndex]
    populationSize, dimension = population.shape
    # Initialize arrays
    distances = np.zeros(populationSize)
    normFitness = np.zeros(populationSize)
    normDistances = np.zeros(populationSize)
    divDistances = np.zeros(populationSize)
    if np.min(fitness) == np.max(fitness):
        # If all fitness values are the same, randomly select an individual
        index = np.random.randint(populationSize)
    else:
        # Get the weighting parameter
        w = get_params(maxIter, iter)
        # Calculate distances
        for i in range(populationSize):
            distances[i] = np.sum(np.abs(best - population[i]))
        minFitness = np.min(fitness)
        maxMinFitness = np.max(fitness) - minFitness
        minDistance = np.min(distances)
        maxMinDistance = np.max(distances) - minDistance
        # Normalize fitness and distances
        normFitness = 1 - (fitness - minFitness) / maxMinFitness
        normDistances = (distances - minDistance) / maxMinDistance
        # Calculate divergence distances
        divDistances = (1 - w) * normFitness + w * normDistances
        # Find the index of the maximum divergence distance
        index = np.argmax(divDistances)
    return index

def get_params(maxIteration, iter):
    if iter > maxIteration:
        w = 0.5
    else:
        fx = round(maxIteration / 1)  # f is 1 in the MATLAB code
        y = iter % fx
        w = (y / fx * -0.6) + 0.6
    return w

def FDBARO(X_train, X_test, y_train, y_test, nPop, MaxIt, Low, Up, Dim, ii):
    print("FDBARO Working")
    PopPos = np.zeros((nPop, Dim))
    PopFit = np.zeros(nPop)
    newPopPos = np.zeros((nPop, Dim))
    newPopFit = np.zeros(nPop)
    PopFit = np.array([evaluate_svr(ind, X_train, y_train, X_test, y_test) for ind in PopPos])
    BestF = np.inf
    BestX = np.array([])
    iterations = []
    accuracy = []
    fitness_values = []
    position_values = []
    Conv_curve = np.zeros(MaxIt)
    for i in range(nPop):
        if PopFit[i] <= BestF:
            BestF = PopFit[i]
            BestX = PopPos[i, :]
    for It in range(1, MaxIt + 1):
        Direct1 = np.zeros((nPop, Dim))
        Direct2 = np.zeros((nPop, Dim))
        theta = 2 * (1 - It / MaxIt)
        for i in range(nPop):
            L = (np.exp(1) - np.exp(((It - 1) / MaxIt) ** 2)) * (np.sin(2 * np.pi * np.random.rand()))
            rd = int(np.ceil(np.random.rand() * Dim))
            Direct1[i, np.random.permutation(Dim)[:rd]] = 1
            c = Direct1[i, :]
            R = L * c
            A = 2 * np.log(1 / np.random.rand()) * theta
            #print("Direct",Direct1)
            if A > 1:
                K = np.concatenate((np.arange(i), np.arange(i + 1, nPop)))
                RandInd = K[np.random.randint(0, nPop - 1)]
                fdbIndex = dFDB(PopPos, PopFit, MaxIt, It)
                newPopPos[i,:] = PopPos[RandInd, :] + R * (PopPos[i, :] - PopPos[fdbIndex, :]) + np.round(0.5 * (0.05 + np.random.rand())) * np.random.randn(Dim)
               
            else:
                Direct2[i, int(np.ceil(np.random.rand() * Dim)) - 1] = 1
                gr = Direct2[i, :]
                H = ((MaxIt - It + 1) / MaxIt) * np.random.randn()
                b = PopPos[i, :] + H * gr * PopPos[i, :]
                newPopPos[i,:] = PopPos[i, :] + R * (np.random.rand(Dim) * b - PopPos[i, :])
                
            newPopPos[i, :] = SpaceBound(newPopPos[i, :], Up, Low)
            newPopFit[i] = evaluate_svr(newPopPos[i, :], X_train, y_train, X_test, y_test)
            
            if newPopFit[i] < PopFit[i]:
                PopFit[i] = newPopFit[i]
                PopPos[i, :] = newPopPos[i,:]
        
        for i in range(nPop):
            if PopFit[i] < BestF:
                BestF = PopFit[i]
                BestX = PopPos[i, :]
      #  Convergence_curve[It-1] = PopFit[i]
        Conv_curve[It - 1] = BestF
        iterations.append(It)
        accuracy.append(1.0 / (1.0 + BestF))
        fitness_values.append(BestF)
    dfc = pd.DataFrame(fitness_values)
    dfc.to_excel(f"{ii}_FDBARO_Fit.xlsx", index=False, header=False)
    position_values.append(BestX)
    dfc = pd.DataFrame(position_values)
    dfc.to_excel(f"{ii}_FDBARO_Pos.xlsx", index=False, header=False)
    best_C=BestX[0]
    best_gamma=BestX[1]
    best_epsilon=BestX[2]
    return best_C, best_gamma,best_epsilon,iterations,Conv_curve,BestF