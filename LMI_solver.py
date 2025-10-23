"""
LMI observer gain design (cvxpy)

Solves for P = P^T > 0 and U such that for each Ai:
    P Ai + Ai^T P - (U C + C^T U^T) + gamma I <= -eps I

Then recovers L = P^{-1} U.

Requires:
    pip install cvxpy
    (and a cvxpy solver such as SCS or CVXOPT)
"""

import numpy as np
import cvxpy as cp
import scipy.linalg as la

# -----------------------
# User inputs / example
# -----------------------
# Example: three fuzzy rules (replace Ai_list with your actual A_i)
n = 6              # state dimension
p = 3              # output dimension (rows of C)
r = 3              # number of fuzzy rules

# Example A_i (you should replace these)
np.random.seed(1)
Ai_list = []
for i in range(r):
    # random stable-ish matrix for demo (you can provide your own)
    M = np.random.randn(n, n) * 0.5
    Ai = M - 0.5 * np.eye(n)
    Ai_list.append(Ai)

# Example C
C = np.eye(p, n)   # full-state measured case (p==n) or adjust

# -----------------------
# CVXPY variables
# -----------------------
P = cp.Variable((n, n), symmetric=True)
U = cp.Variable((n, p))   # U = P * L
gamma = cp.Variable(nonneg=True)  # margin scalar

eps = 1e-6
constraints = []

# P must be positive definite
constraints += [P >> eps * np.eye(n)]

# For each fuzzy rule add LMI:
for Ai in Ai_list:
    # build symmetric expression
    # S = P Ai + Ai^T P - (U C + C^T U^T) + gamma I + Q
    left = P @ Ai + Ai.T @ P - (U @ C + (U @ C).T)
    S = left + gamma * np.eye(n) + eps * np.eye(n)
    # require S <= -eps I  <=> S + eps I <= 0, here we already added eps
    constraints += [S << -eps * np.eye(n)]

# Optional: bound gamma to avoid trivially large gamma (not necessary)
constraints += [gamma <= 1e3]

# Objective: minimize gamma + a small weight on trace(P) to keep P modest
obj = cp.Minimize(gamma + 1e-3 * cp.trace(P))

prob = cp.Problem(obj, constraints)

# Solve
print("Solving LMIs for observer gain L ...")
prob.solve(solver=cp.SCS, verbose=True)  # try 'SCS' or 'CVXOPT' if available

if prob.status not in ["infeasible", "unbounded"]:
    P_val = P.value
    U_val = U.value
    gamma_val = gamma.value
    # Recover L = P^{-1} U
    try:
        L = la.solve(P_val, U_val)   # more stable than np.linalg.inv(P) @ U
    except Exception as ex:
        L = np.linalg.inv(P_val) @ U_val
    print(f"Solution found. gamma = {gamma_val:.6e}")
    print("P (cond):", np.linalg.cond(P_val))
    # Check eigenvalues of (Ai - L C)
    for i, Ai in enumerate(Ai_list):
        eigs = np.linalg.eigvals(Ai - L @ C)
        print(f"Rule {i+1}: eig(Ai - L C) =")
        print(np.round(eigs, 5))
else:
    print("Problem status:", prob.status)
    raise RuntimeError("LMI problem infeasible or unbounded. Try relaxing constraints or providing different Ai/C.")

# Optionally save L and P
np.savez("observer_L_P.npz", L=L, P=P_val, gamma=gamma_val)
print("Saved L and P to observer_L_P.npz")
