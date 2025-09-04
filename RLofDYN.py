import numpy as np 
import os 
import fitting_func_all as fit 
from tqdm import tqdm
import warnings 
import matplotlib.pyplot as plt 

ntimepts = 41
nodesize = [113,131, 160, 102, 152, 164]
np.float_ = np.float64

ind = 1
for size in nodesize:

    temp = np.loadtxt('./insecta-ant-colony{0}/insecta-ant-colony{0}.edges'.format(ind)).astype(int)
    temp = temp[:,[0,1,3]]

    #convert dynamic edgelist to adjacency matrix
    dynmat = np.zeros((size, size,ntimepts))

    for tt in range(ntimepts):
        templist = temp[temp[:,2]==(tt+1)][:,0:2]
        dynmat[templist[:,0]-1,templist[:,1]-1,tt] = 1
        dynmat[templist[:,1]-1,templist[:,0]-1,tt] = 1
        
    np.save('antdynmat{0}.npy'.format(ind),dynmat)
    ind = ind + 1




time_start = 0 
time_end   = 1
time_grid  = np.linspace(time_start, time_end, 41)


ind = 1
niter = 5000
for size in nodesize:

    demb = fit.Innet(nodesize=size, 
                emb_dim= 6, 
                nbasis= 12, 
                niter = niter,
                basisorder = 3,
                time_grid = time_grid,
                lambda1 = 1e-4,
                lambda2 = 1e-4)
    adjmat = np.load('antdynmat{0}.npy'.format(ind))
    alpha_coefestmat, beta_est = demb.optimize(data = adjmat)
    alpha_result = alpha_coefestmat[:,:,:,niter-1]
    beta_result = beta_est[:,:,niter-1]
    np.save('./alpha_coefest_{0}.npy'.format(ind), alpha_result)
    np.save('./beta_est.npy_{0}'.format(ind), beta_result)        
    ind = ind + 1

    