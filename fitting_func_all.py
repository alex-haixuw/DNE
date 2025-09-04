import numpy as np 
np.float_ = np.float64
from skfda.representation.basis import BSplineBasis 
from sklearn.cluster import KMeans
from tqdm.auto import tqdm
import warnings 
warnings.filterwarnings("ignore")



class Innet(object):
    
    def __init__(self, nodesize, emb_dim, nbasis, niter, basisorder, time_grid,lambda1, lambda2) -> None:
        self.nodesize = int(nodesize)
        self.emb_dim = int(emb_dim)
        self.nbasis = int(nbasis)
        self.niter = int(niter)
        self.time_grid = time_grid
        self.basisorder = int(basisorder)
        if lambda1 == None:
            self.lambda1 = 1e-5
        else:
            self.lambda1 = lambda1
        if lambda2 == None:
            self.lambda2 = 1e-5
        else:
            self.lambda2 = lambda2
        
    def getbasis(self,eval_grid, Dorder = 0):
    
        time_start = eval_grid[0]
        time_end   = eval_grid[-1]
        bss = BSplineBasis((time_start,time_end),n_basis = self.nbasis, order = self.basisorder)
        basismat = bss(eval_grid, derivative = Dorder)[:,:,0].T
        
        self.basismat = basismat
        
        return basismat 
        
        
    def _initialization(self,alpha_init = None, beta_init = None):
        if alpha_init == None:
            alpha_init = np.random.normal(size = (self.nodesize *self.nbasis * self.emb_dim,))
        if beta_init == None:
            beta_init = np.random.normal(size = (self.nodesize * self.emb_dim,))
            
        self.alpha_init = alpha_init.reshape((self.nodesize,  self.emb_dim, self.nbasis))
        self.beta_init = beta_init.reshape((self.nodesize, self.emb_dim))
        
    def optimize(self, data, alpha_init = None, beta_init = None, stepsize_a = None, stepsize_b = None):

        if stepsize_a == None:
            stepsize_a = 1e-3

        if stepsize_b == None:
            stepsize_b = 1e-3

        self._initialization(alpha_init = alpha_init, beta_init = beta_init)

        alpha_coefest = np.empty((self.nodesize, self.emb_dim, self.nbasis,self.niter))
        beta_est      = np.empty((self.nodesize, self.emb_dim, self.niter))

        alpha_coefest[:,:,:,0] = self.alpha_init
        beta_est[:,:,0]        = self.beta_init

        iter = 0
        alpha_coefestmat = alpha_coefest[:,:,:,iter].reshape((self.nodesize, self.nbasis * self.emb_dim))
        kmeans_alpha = KMeans(n_clusters=4,n_init='auto')
        kmeans_beta = KMeans(n_clusters=4,n_init='auto')
        temp_alpha = kmeans_alpha.fit(alpha_coefestmat)

        beta_estmat     = beta_est[:,:,iter]
        temp_beta = kmeans_beta.fit(beta_estmat)
        basismat = self.getbasis(eval_grid=self.time_grid) #depends on time grid
        quadmat = self.quadature(self.nbasis)
        

        for iter in tqdm(range(1,self.niter)):
        #for iter in range(1,self.niter):
            #Step 1 
            for node in range(self.nodesize):
                temp = (basismat @ alpha_coefest[node,:,:,iter-1].T) @ beta_est[:,:,iter-1].T
                pij  = np.exp(temp) / ( 1 + np.exp(temp))
                node_alpha_center = kmeans_alpha.cluster_centers_[kmeans_alpha.labels_[node]].reshape((self.emb_dim,self.nbasis))
                for dim in range(self.emb_dim):
                    overtime = np.mean(np.multiply(np.expand_dims(beta_est[:,dim,iter-1],1), (data[node,:,:]  - pij.T)),0)
                    alpha_coefest[node,dim,:,iter] = alpha_coefest[node,dim,:,iter-1] + stepsize_a * np.sum(np.multiply(np.expand_dims(overtime,1),basismat),0) - 2*self.lambda1 * alpha_coefest[node,dim,:,iter-1]  @ quadmat - 2 * self.lambda2 * (alpha_coefest[node,dim,:,iter-1] - node_alpha_center[dim,:]) @ quadmat
            #step 2
            for node in range(self.nodesize):
                A = alpha_coefest[:,:,:,iter] @ basismat.T
                A = np.transpose(A, (0,2,1))
                B = beta_est[node,:,iter-1]
                temp = A @ B
                pij  = np.exp(temp) / ( 1 + np.exp(temp))
                asd = np.multiply(A,np.expand_dims(data[:,node,:] - pij,2))
                node_beta_center = kmeans_beta.cluster_centers_[kmeans_beta.labels_[node]]
                beta_est[node,:,iter] = beta_est[node,:,iter-1] + stepsize_b * np.sum(asd,(0,1)) - 2 * self.lambda1 * beta_est[node,:,iter-1] - 2 * self.lambda2 * (beta_est[node,:,iter-1] - node_beta_center)
                
            #step 3 
            alpha_coefestmat = alpha_coefest[:,:,:,iter].reshape((self.nodesize, self.nbasis * self.emb_dim))
            tempalpha = kmeans_alpha.fit(alpha_coefestmat)
            
            beta_estmat     = beta_est[:,:,iter]
            tempbeta = kmeans_beta.fit(beta_estmat)
        

        return alpha_coefest, beta_est
    
    
    
    def loglikelihood(self,data,in_embeddings, out_embeddings):
        
        temp = np.transpose(in_embeddings, (0,2,1))
        loglik = np.sum(np.multiply(temp @ out_embeddings.T,data) - np.log(1 + np.exmp(temp @ out_embeddings.T)))
   
        return loglik
    
    def penalty1_alpha(self, alphaest):
        quadmat = self.quadature(self.nbasis)
        penalty_vec = np.zeros((self.nodesize, ))
        for node in range(self.nodesize):
            penalty_vec[node] = alphaest[node,:] @ quadmat @ alphaest[node,:].T
        penalty1 = self.lambda1 * np.sum(penalty_vec)
        return penalty1
    
    def penalty2_alpha(self, alphaest, alpha_clustercenter, alpha_clusterassignment):
        quadmat = self.quadature(self.nbasis)
        penalty_vec = np.zeros((self.nodesize, ))
        for node in range(self.nodesize):
            penalty_vec[node] = (alphaest[node,:] - alpha_clustercenter[alpha_clusterassignment[node],:]) @ quadmat @ (alphaest[node,:] - alpha_clustercenter[alpha_clusterassignment[node],:]).T
        penalty2 = self.lambda2 * np.sum(penalty_vec)
        return penalty2
    
    def penalt1_beta(self, betaest, beta_clustercenter):
        penalty_vec = np.zeros((self.nodesize, ))
        for node in range(self.nodesize):
            penalty_vec[node] = betaest[node,:] @ betaest[node,:].T
        penalty1 = self.lambda1 * np.sum(penalty_vec)
        return penalty1

    def penalt2_beta(self, betaest, beta_clustercenter, beta_clusterassignment):
        penalty_vec = np.zeros((self.nodesize, ))
        for node in range(self.nodesize):
            penalty_vec[node] = (betaest[node,:] - beta_clustercenter[beta_clusterassignment[node],:]) @ (betaest[node,:] - beta_clustercenter[beta_clusterassignment[node],:]).T
        penalty2 = self.lambda2 * np.sum(penalty_vec)
        return penalty2

    def quadature(self, nbasis, delta = None, time_start = None, time_end = None, Dorder = 0):

        nbasis = self.nbasis

        if delta == None:
            delta = 1e-2

        if time_start == None:
            time_start = 0
        else:
            time_start = self.time_grid[0]
        
        if time_end == None:
            time_end = 1
        else:
            time_end = self.time_grid[-1]
        
        quadmat  = np.zeros((nbasis,nbasis))

        quadpts  = np.arange(time_start, (time_end+delta), delta)
        nquadpts = quadpts.shape[0]
        quadwts  = np.concatenate(([1],np.tile([4,2], int((nquadpts -1)/2))))
        quadwts[nquadpts-1] = 1
        quadwts = quadwts * delta / 3
        basismat = self.getbasis(Dorder = Dorder, eval_grid= quadpts)
        
        quadmat = basismat.T @ (np.multiply(basismat, np.expand_dims(quadwts,1)))

        return quadmat 