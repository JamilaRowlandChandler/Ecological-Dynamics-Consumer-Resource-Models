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
from community_level_properties import eigenspectrum
#from community_level_properties import dynamical_stats

# %%

def dynamical_stats(community,
                    leading_eigenvalues,
                    timewindow : list[int] = [150, -1]):

    '''
    leading_eigenvalues : array, one per simulation in community.ODE_sols.
        Real part of the leading Jacobian eigenvalue at each simulation's
        final state, from eigenspectrum(). Computed outside this function.

    Returns a list with one dict (row) per simulation, in the order of
    community.ODE_sols, ready for pd.DataFrame(rows).

    Per-simulation columns:
        simulation, leading_eigenvalue, settled, fixed_state (cluster label of
        settled simulations, NaN if unsettled), temporal_stability (mean CV
        over time, averaged over species and resources), community_turnover,
        distance_between_sims (mean distance to every other simulation),
        phiR_cum, phiN_cum
    Community-level columns (same value repeated on every row):
        frac_unsettled, n_fixed_states, p_different
    '''

    abundances = [sol.y[:, timewindow[0]:timewindow[1]].T
                  for sol in community.ODE_sols]

    n_sims = len(abundances)
    leading_eigenvalues = np.asarray(leading_eigenvalues)

    # (n_sims, n_vars) CV of each species/resource over time -> one value per simulation
    temporal_stability = np.mean(coefficient_variation(abundances), axis=1)

    dist_sims = cosine_distance_matrix(abundances)
    within_sim = np.round(np.diagonal(dist_sims), 6)

    within_between_sim = norm_similarity_between_simulations(dist_sims,
                                                             within_sim)

    # mean distance from each simulation to every other simulation
    # (diagonal of within_between_sim is 0)
    if n_sims > 1:

        distance_between_sims = within_between_sim.sum(axis=1) / (n_sims - 1)

    else:

        distance_between_sims = np.full(n_sims, np.nan)

    fixed_point_stats = n_fixed_point_states(within_between_sim,
                                             leading_eigenvalues,
                                             abundances,
                                             community.no_species)

    fixed_state_labels = fixed_point_stats.pop('fixed_state_labels')

    cumulative_diversity = total_community_diversity(community.no_resources,
                                                     abundances)

    rows = [dict(simulation = i,
                 leading_eigenvalue = leading_eigenvalues[i],
                 settled = bool(leading_eigenvalues[i] < 0),
                 fixed_state = fixed_state_labels[i],
                 temporal_stability = temporal_stability[i],
                 community_turnover = within_sim[i],
                 distance_between_sims = distance_between_sims[i],
                 phiR_cum = cumulative_diversity['phiR_overtime'][i],
                 phiN_cum = cumulative_diversity['phiN_overtime'][i]
                 ) | fixed_point_stats
            for i in range(n_sims)]

    return rows

def n_fixed_point_states(E,
                         leading_eigenvalues,
                         abundances,
                         S,
                         c_state = 0.5,
                         survival_threshold = 1e-4):

    '''

    Stage 1: a simulation is "settled" (at a stable fixed point) if the
    leading eigenvalue of the Jacobian at its final state is negative,
    and "unsettled" otherwise.

    Stage 2: only settled simulations are clustered. Two distinct fixed points
    that differ in one of n surviving species have E ~ 2/n, so the clustering
    threshold is c_state / n, with n the median number of surviving species
    (approx. phi_N * M). This is the M-normalisation.
    
    Unsettled simulations are NOT clustered: over a finite window their
    time-averages do not converge, so they spuriously look like many states.

    p_different: probability that two randomly chosen settled simulations end
    at different fixed points, i.e. 1 - sum_k p_k^2 over basin fractions p_k
    (Gini-Simpson index of the basins). Estimated as the fraction of pairs of
    settled simulations in different clusters, so its expected value does not
    depend on the number of simulations (unlike n_fixed_states, which grows
    as more rare basins are found). NaN if fewer than 2 settled simulations.

    fixed_state_labels: per simulation, the label (1, 2, ...) of the fixed
    point a settled simulation reached; NaN for unsettled simulations.

    '''

    settled = leading_eigenvalues < 0
    unsettled = ~settled
    n_settled = settled.sum()
    p_different = np.nan
    fixed_state_labels = np.full(len(leading_eigenvalues), np.nan)

    if n_settled == 0:

        n_fixed = 0

    elif n_settled == 1:

        n_fixed = 1
        fixed_state_labels[settled] = 1

    else:

        n_survivors = np.median([np.sum(abundance[-1, :S] > survival_threshold)
                                 for abundance, s in zip(abundances, settled)
                                 if s])
        threshold = c_state / max(n_survivors, 1)

        labels = community_state_labels(E[np.ix_(settled, settled)],
                                        threshold)
        n_fixed = len(np.unique(labels))
        fixed_state_labels[settled] = labels

        _, basin_sizes = np.unique(labels, return_counts=True)
        n_pairs = n_settled * (n_settled - 1) / 2
        n_same_pairs = np.sum(basin_sizes * (basin_sizes - 1) / 2)
        p_different = 1 - n_same_pairs / n_pairs

    frac_unsettled = unsettled.mean()

    return dict(frac_unsettled = frac_unsettled,
                n_fixed_states = n_fixed,
                p_different = p_different,
                fixed_state_labels = fixed_state_labels)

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

def community_state_labels(E,
                           threshold=0.05):

    '''
    Cluster label for each simulation (same clustering as n_community_states).
    '''

    E = np.clip(np.nan_to_num(E, nan=1e5), 0, None)
    np.fill_diagonal(E, 0)

    Z = linkage(squareform(E, checks=False), method='average')
    labels = fcluster(Z,
                      t=threshold,
                      criterion='distance')

    return labels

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
    
def coefficient_variation(abundances,
                          axis=0):
    
    comb_abundances = np.stack(abundances)
    
    with np.errstate(invalid='ignore', divide='ignore'):
        
        return np.std(comb_abundances,
                      axis=axis + 1) / np.mean(comb_abundances,
                                               axis=axis + 1)
    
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

    community.ODE_sols = multistab_sims
    # leading Jacobian eigenvalue at each simulation's final state 
    
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in multistab_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))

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

    community.ODE_sols = chaotic_sims
    # leading Jacobian eigenvalue at each simulation's final state
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in chaotic_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))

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
    
    community.ODE_sols = multistab_sims
    # leading Jacobian eigenvalue at each simulation's final state
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in multistab_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))
    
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
    
    community.ODE_sols = chaotic_sims
    # leading Jacobian eigenvalue at each simulation's final state
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in chaotic_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))
    
community2()   

# %%

def community3():
    
    M = 50

    mu = 145.0
    sigma = 3.0
    rho = 0.4
    epsilons = [1e-5, 1]
    n_states = 2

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
    
    fig, axs = plt.subplots(1, 1, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")

    axs.plot(multistab_sims[0].t,
             multistab_sims[0].y[:M, :].T)
        

    community.ODE_sols = multistab_sims
    # leading Jacobian eigenvalue at each simulation's final state 
    
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in multistab_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))

    # WITH EPSILON = 1, communities should exhibit chaos   
    community.timescale_separation(epsilon_r = epsilons[1])

    chaotic_sims = community.simulate_community(t_end = 7000,
                                                no_init_cond = n_states,
                                                assign = False)
    
    fig, axs = plt.subplots(1, 1, 
                            sharex=True,
                            sharey=True,
                            layout="constrained")

    axs.plot(chaotic_sims[0].t,
             chaotic_sims[0].y[:M, :].T)

    community.ODE_sols = chaotic_sims
    # leading Jacobian eigenvalue at each simulation's final state
    leading_eigs = np.array([eigenspectrum(community, sol.y[:, -1])['leading_val'].real
                             for sol in chaotic_sims])
    print(pd.DataFrame(dynamical_stats(community, leading_eigs)))

community3()
