from iodata import load_one
import os
import numpy as np
import sys
from utils.connectivity import parse_gaussian_connectivities
print(os.getcwd())
bonds, angles = parse_gaussian_connectivities("bonding/lig.log")
mol = load_one("bonding/lig.fchk")
hess=mol.athessian
#mol_log = load_one("ffprime/bonding/lig.log",fmt="gaussianlog") connectivities from IODATA parsing can be used in the future
evals,evecs = np.linalg.eigh(hess)
N=len(mol.atnums)
if any(val < 0 for val in evals[:-6]):
    print(f"Negative eigenvalues detected, transforming Hessian")
    hess_inv = np.zeros((3 * N, 3 * N))
    evals = [1.0 if val < 0 and i < len(evals) - 6 else val for i, val in enumerate(evals)] # change negative eigenvalues for 1.0 a.u. 
    evals_m=np.zeros([3 * N, 3 * N]) # build a eigenvalues matrix
    for i in range(len(evals)):
    	evals_m[i][i] = evals[i] + evals_m[i][i] # asign eigenvalues to the matrix
    t_evecs=np.transpose(evecs) # build transpose of eigenvector 
    hess_inv= np.einsum("ij,jk,kl", evecs,evals_m,t_evecs) # get a new hessian with the transformed eigenvalues  
    hess_inv=(hess_inv* (627.509391)) / (0.529**2) # get hessian matrix in Kcal/mol
else:
    hess_inv = (hess * 627.509391) / (0.529**2)  # Convert to Kcal/mol/Å²
def is_real_symmetric(matrix, tol=1e-8):
    is_real = np.isrealobj(matrix)
    is_symmetric = np.allclose(matrix, matrix.T, atol=tol)
    return is_real and is_symmetric
is_real_symmetric(hess)
