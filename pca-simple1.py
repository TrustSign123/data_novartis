# -*- coding: utf-8 -*-
"""
Created on Thu Jun 20 19:29:23 2019

@author: User
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
X=np.array([[2.5,0.5,2.2,1.9,3.1,2.3,2,1,1.5,1.1],
            [2.4,0.7,2.9,2.2,3.0,2.7,1.6,1.1,1.6,0.9]])
X=X.T
x=[2.5,0.5,2.2,1.9,3.1,2.3,2,1,1.5,1.1]
y=[2.4,0.7,2.9,2.2,3.0,2.7,1.6,1.1,1.6,0.9]
plt.scatter(x,y,label= "stars", color= "red",  marker= "*")
Y = StandardScaler().fit_transform(X)
# Compute the mean of the data
mean_vec = np.mean(Y, axis=0)
# Compute the covariance matrix
cov_mat = (Y - mean_vec).T.dot((Y - mean_vec)) / (Y.shape[0]-1)
# OR we can do this with one line of numpy:
cov_mat = np.cov(Y.T)
# Compute the eigen values and vectors using numpy
eig_vals, eig_vecs = np.linalg.eig(cov_mat)
# Make a list of (eigenvalue, eigenvector) tuples
eig_pairs = [(np.abs(eig_vals[i]), eig_vecs[:,i]) for i in range(len(eig_vals))]
# Sort the (eigenvalue, eigenvector) tuples from high to low
print(cov_mat)
print(eig_vals)
print(eig_vecs)
pc=[[.70710678],
    [.70710678]]
RX=np.matmul(X,pc)
plt.plot(RX,RX)
print(RX)
