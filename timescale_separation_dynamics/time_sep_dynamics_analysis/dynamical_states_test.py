# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 12:15:07 2026

@author: jamil
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path
from scipy.spatial.distance import pdist, cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from matplotlib import pyplot as plt

# %%

HERE = Path(__file__).resolve()
       
REPO_ROOT = HERE.parents[2]

sys.path.insert(0, str(REPO_ROOT / "consumer_resource_modules"))
from models import Consumer_Resource_Model
#from community_level_properties import dynamical_stats

# %%

def dynamical_stats(community, 
                    timewindow : list(int, int) = [150, -1]):
    
    abundances = [sol.y[:, timewindow[0]:timewindow[1]].T
                  for sol in community.ODE_sols]
    
    dist_sims = cosine_distance_matrix(abundances)
    within_sim = np.round(np.diagonal(dist_sims), 6)
    
    within_between_sim = norm_similarity_between_simulations(dist_sims, 
                                                             within_sim)
    
    n_unique_states = n_community_states(within_between_sim)
    
    turnover_stats = dict(community_turnover = np.mean(within_sim),
                          distance_between_sims = \
                              np.mean(within_between_sim[~np.eye(within_between_sim.shape[0],
                                                                 dtype=bool)]),
                              n_unique_states = n_unique_states)
    
    cumulative_diversity = total_community_diversity(community.no_resources,
                                                     abundances)
    
    mean_cum_diversity = dict(mean_phiR_cum = np.mean(cumulative_diversity['phiR_overtime']),
                              mean_phiN_cum = np.mean(cumulative_diversity['phiN_overtime']))
    
    return turnover_stats | mean_cum_diversity
    
def norm_similarity_between_simulations(dist_sims, 
                                        within_sim):
    
    tot_within_sim = within_sim[:, None] + within_sim[None, :]
    
    within_between_sim = 2*dist_sims - tot_within_sim
    np.fill_diagonal(within_between_sim, 0)
    
    return within_between_sim

def cosine_distance_matrix(arrays):
    
    def mean_cosine_dist_local(array):
        
        with np.errstate(invalid='ignore', divide='ignore'):
            
            distance =  np.nanmean(array / np.linalg.norm(array,
                                                          axis=1,
                                                          keepdims=True),
                                   axis=0)
            
        return distance
            
            
    
    mean_distances = np.array([mean_cosine_dist_local(array)
                               for array in arrays])
   
    return 1 - mean_distances @ mean_distances.T 

def mean_cosine_distance(array0,
                         array1 = None):
    
    if array1 is not None:
        
        cosine_array = cdist(array0,
                             array1,
                             metric='cosine')
        
    else: 
    
        cosine_array = pdist(array0,
                             metric='cosine')
    
    return np.nanmean(cosine_array) 

def n_community_states(E,
                       threshold=0.05):

    E = np.clip(np.nan_to_num(E, nan=1e5), 0, None)
    np.fill_diagonal(E, 0)

    Z = linkage(squareform(E, checks=False), method='average')
    labels = fcluster(Z,
                      t=threshold,
                      criterion='distance')
    
    unique_states = len(np.unique(labels))

    return unique_states

def total_community_diversity(M, 
                              abundances,
                              axis=1):
    
    def total_diversity(y,
                        axis):
        
        return np.any(y > 1e-4, axis= 1 - axis).sum()/y.shape[axis]
    
    if axis == 0:
        
        return {'phiR_overtime' : [total_diversity(abundance[M:, :],
                                                   axis)
                                   for abundance in abundances],
                'phiN_overtime' : [total_diversity(abundance[:M, :],
                                                   axis)
                                   for abundance in abundances]}

    
    elif axis == 1:
        
        return {'phiR_overtime' : [total_diversity(abundance[:, M:],
                                                   axis)
                                   for abundance in abundances],
                'phiN_overtime' : [total_diversity(abundance[:, :M],
                                                   axis)
                                   for abundance in abundances]}
    
# %%

def community1():
    
    M = 50

    mu = 145.0
    sigma = 1.6
    rho = 0.4
    epsilons = [1e-5, 1]
    n_states = 25

    community = Consumer_Resource_Model("Self-limiting resource supply",
                                        M,
                                        M)

    community.growth_consumption_rates('coupled by rho',
                                       mu_c = mu/M,
                                       sigma_c = sigma/np.sqrt(M),
                                       mu_g = mu/M,
                                       sigma_g = sigma/np.sqrt(M),
                                       rho = rho)
    community.model_specific_rates()

    # WITH EPSILON = 1E-5, communities should exhibit multistability
    community.timescale_separation(epsilon_r = epsilons[0])
        

    multistab_sims = community.simulate_community(t_end = 7000,
                                                  no_init_cond = n_states,
                                                  assign = False)

    # CHECK TO SEE WHETHER COMMUNITIES REACH DIFFERENT STATES 
    # INSPECT IMAGES ONLY
    fig, axs = plt.subplots(5, 5, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")

    for ax, simulation in zip(axs.flatten(),
                              multistab_sims):
        
        ax.plot(simulation.t,
                simulation.y[:M, :].T)
        
    plt.show()

    print(dynamical_stats(community))

    # WITH EPSILON = 1, communities should exhibit chaos   
    community.timescale_separation(epsilon_r = epsilons[1])

    chaotic_sims = community.simulate_community(t_end = 7000,
                                                no_init_cond = n_states,
                                                assign = False)

    fig, axs = plt.subplots(5, 5, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")

    for ax, simulation in zip(axs.flatten(),
                              chaotic_sims):
        
        ax.plot(simulation.t,
                simulation.y[:M, :].T)
        
    plt.show()

    print(dynamical_stats(community))

community1()

# %%

def community2():
  
    M = 50
    
    mu_c = 145.0
    sigma_c = 1.6
    mu_y = 1.0
    sigma_y = 0.137
    epsilons = [1e-5, 1]
    n_states = 25
    
    community = Consumer_Resource_Model("Self-limiting resource supply",
                                        M,
                                        M)
    
    community.growth_consumption_rates('growth function of consumption',
                                       mu_c = mu_c/M,
                                       sigma_c = sigma_c/np.sqrt(M),
                                       mu_g = mu_y,
                                       sigma_g = sigma_y)
    community.model_specific_rates()
    
    # WITH EPSILON = 1E-5, communities should exhibit multistability
    community.timescale_separation(epsilon_r = epsilons[0])
        
    
    multistab_sims = community.simulate_community(t_end = 7000,
                                                  no_init_cond = n_states,
                                                  assign = False)
    
    # CHECK TO SEE WHETHER COMMUNITIES REACH DIFFERENT STATES 
    # INSPECT IMAGES ONLY
    fig, axs = plt.subplots(5, 5, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")
    
    for ax, simulation in zip(axs.flatten(),
                              multistab_sims):
        
        ax.plot(simulation.t,
                simulation.y[:M, :].T)
        
    plt.show()
    
    print(dynamical_stats(community))
    
    # WITH EPSILON = 1, communities should exhibit chaos   
    community.timescale_separation(epsilon_r = epsilons[1])
    
    chaotic_sims = community.simulate_community(t_end = 7000,
                                                no_init_cond = n_states,
                                                assign = False)
    
    fig, axs = plt.subplots(5, 5, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")
    
    for ax, simulation in zip(axs.flatten(),
                              chaotic_sims):
        
        ax.plot(simulation.t,
                simulation.y[:M, :].T)
        
    plt.show()
    
    print(dynamical_stats(community))
    
community2()   
    
