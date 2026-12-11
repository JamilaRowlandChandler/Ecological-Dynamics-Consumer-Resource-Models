# -*- coding: utf-8 -*-
"""
Created on Sat Sep 14 10:24:02 2024

@author: jamil
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from typing import TYPE_CHECKING, Union, Literal
from copy import deepcopy
import sys
from scipy.stats import binned_statistic
from scipy.linalg import eig, schur
from pathlib import Path
from scipy.spatial.distance import pdist, cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster

########## type checking ########

if TYPE_CHECKING:
    
    here = Path(__file__).resolve()
    
    sys.path.insert(0, str(here.parents[0]))
    from models import SL_CRM, SL_SI_CRM, SL_TL_CRM, ES_CRM, Hybrid_CRM
    from effective_LV_models import eLV_SL, eLV_ES, gLV
    
# %%

#print(f"eLV_SL id: {id(eLV_SL)}")
#print(f"eLV_SL module: {eLV_SL.__module__}")

# %%
########### Community properties #############

class CommunityPropertiesInterface:
        
    def calculate_community_properties(self,
                                       sensitivity_distribution : bool = False):
        '''
        
        Call methods that calculate the moments of the species and resource
        abundance distribution, then assign them as attributes to the 
        consumer resource model object.

        Parameters
        ----------
        average_property : Bool, optional
            Whether or not to calculate community properties at the end of simulations (False)
            or over as an average over some time period (True). The default is False.
        time_window : float, optional
            If average_property is True, this is the time window to calculate
            community properties over. The default is 500.

        Returns
        -------
        None.

        '''
        
        trophic_levels = getattr(self, "trophic_levels", None)
        
        if trophic_levels is None:
            
            self.assign_abundance_distribution("species",
                                                 [0, self.no_species])
            
            self.assign_abundance_distribution("resource",
                                                 [self.no_species, None])  # None, not -1 or -0: slice runs to the last resource
            
            if sensitivity_distribution == True:
            
                self.assign_sensitivity_distribution()
        
        else:
            
            pool_idx = np.append(0, np.cumsum(self.pool_sizes))
            
            for i in np.arange(0, trophic_levels):
                
                self.assign_abundance_distribution("TL_" + str(i + 1),
                                                     [pool_idx[i],
                                                      pool_idx[i+1]])
            
    def assign_abundance_distribution(self,
                                      attr_name : str,
                                      attr_idx : int):
        
        distributions = \
            [self.abundance_distribution(simulation.y[attr_idx[0] : attr_idx[1],
                                                        -1])    
             for simulation in self.ODE_sols] 
        
        # assign survival fraction
        setattr(self,
                attr_name + "_survival_fraction",
                [dist[0] for dist in distributions])
        
        # assign average abundance
        
        setattr(self,
                attr_name + "_avg_abundance",
                [dist[1] for dist in distributions])
        
        # assign 2nd moment in bundance distribution
        setattr(self,
                attr_name + "_abundance_fluctuations",
                [dist[2] for dist in distributions])
             
    def abundance_distribution(self,
                               abundances : npt.NDArray,
                               extinct_thresh : float = 1e-4):
        
        '''
        
        Calculate the moments of the species and resource abundance distribution

        Parameters
        ----------
        abundances : np.ndarray
            Abundances of some variable, either over a time frame or at the end of simulations.
        extinct_thresh : float, optional
            Extinction threshold for the variable. The default is 1e-4.

        Returns
        -------
        zeroth_moment : float
            0th moment of the abundance distribution.
        first_moment : float
            1st moment of the abundance distribution.
        second_moment : float
            1st moment of the abundance distribution.

        '''
        
        zeroth_moment = \
            np.count_nonzero(abundances > extinct_thresh)/len(abundances)
            
        first_moment = np.mean(abundances)
        
        second_moment = np.mean(abundances**2)
        
        return zeroth_moment, first_moment, second_moment
    
    def assign_sensitivity_distribution(self):
        
        distributions = \
            [self.sensitivity_distribution(simulation.y)    
             if np.ndim(simulation.y) > 1
             else {}
             for simulation in self.ODE_sols]
                        
        setattr(self,
                "consumption_sensitivity",
                distributions)
    
    def sensitivity_distribution(self,
                                 abundances : npt.NDArray):
        
        if abundances.shape[1] < 10:
            
            outputs = [self.dRdconsumption(abundances, i) 
                       for i in np.arange(-abundances.shape[1], 0, 1)]
        
        else:
        
            outputs = [self.dRdconsumption(abundances, i) 
                       for i in np.arange(-10, 0, 1)]
        
        concat_outputs = [np.concatenate([output[i] for output in outputs])
                          for i in range(3)]
        
        consumption_sensitivities = {key : binned_statistic(concat_outputs[0],
                                                            var,
                                                            statistic='mean',
                                                            bins=15).statistic
                                     for key, var in zip(['x',
                                                          'R',
                                                          'dRdx2'],
                                                         concat_outputs)}
        
        return consumption_sensitivities
    
    def dRdconsumption(self,
                       abundances : npt.NDArray,
                       i : int):
        
        species = abundances[:self.no_species, i]
        resources = abundances[self.no_species:, i]
        
        tot_c = np.sum(self.consumption * species, axis=1)
        
        sort_idx = np.argsort(tot_c)
        
        sorted_tot_c = tot_c[sort_idx]
        sorted_resources = resources[sort_idx]
        
        dRdtotC = np.gradient(sorted_resources, sorted_tot_c)**2
        
        return sorted_tot_c, sorted_resources, dRdtotC
            
###########################################################################################################

# %%
########### Community properties #############

class CommunityPropertiesInterface_LV:
        
    def calculate_community_properties(self,
                                       sensitivity_distribution : bool = False):
        '''
        
        Call methods that calculate the moments of the species and resource
        abundance distribution, then assign them as attributes to the 
        consumer resource model object.

        Parameters
        ----------
        average_property : Bool, optional
            Whether or not to calculate community properties at the end of simulations (False)
            or over as an average over some time period (True). The default is False.
        time_window : float, optional
            If average_property is True, this is the time window to calculate
            community properties over. The default is 500.

        Returns
        -------
        None.

        '''
        
            
        self.assign_abundance_distribution("species",
                                           [0, self.no_species])
            
    def assign_abundance_distribution(self,
                                      attr_name : str,
                                      attr_idx : int):
        
        distributions = \
            [self.abundance_distribution(simulation.y[attr_idx[0] : attr_idx[1],
                                                      -1])    
             for simulation in self.ODE_sols] 
        
        # assign survival fraction
        setattr(self,
                attr_name + "_survival_fraction",
                [dist[0] for dist in distributions])
        
        # assign average abundance
        
        setattr(self,
                attr_name + "_avg_abundance",
                [dist[1] for dist in distributions])
        
        # assign 2nd moment in bundance distribution
        setattr(self,
                attr_name + "_abundance_fluctuations",
                [dist[2] for dist in distributions])
             
    def abundance_distribution(self,
                               abundances : npt.NDArray,
                               extinct_thresh : float = 1e-4):
        
        '''
        
        Calculate the moments of the species and resource abundance distribution

        Parameters
        ----------
        abundances : np.ndarray
            Abundances of some variable, either over a time frame or at the end of simulations.
        extinct_thresh : float, optional
            Extinction threshold for the variable. The default is 1e-4.

        Returns
        -------
        zeroth_moment : float
            0th moment of the abundance distribution.
        first_moment : float
            1st moment of the abundance distribution.
        second_moment : float
            1st moment of the abundance distribution.

        '''
        
        zeroth_moment = \
            np.count_nonzero(abundances > extinct_thresh)/len(abundances)
            
        first_moment = np.mean(abundances)
        
        second_moment = np.mean(abundances**2)
        
        return zeroth_moment, first_moment, second_moment
    
    def assign_sensitivity_distribution(self):
        
        distributions = \
            [self.sensitivity_distribution(simulation.y)    
             if np.ndim(simulation.y) > 1
             else {}
             for simulation in self.ODE_sols]
                        
        setattr(self,
                "interaction_sensitivity",
                distributions)
    
    def sensitivity_distribution(self,
                                 abundances : npt.NDArray):
        
        if abundances.shape[1] < 10:
            
            outputs = [self.dNdinteractions(abundances, i) 
                       for i in np.arange(-abundances.shape[1], 0, 1)]
        
        else:
        
            outputs = [self.dNdinteractions(abundances, i) 
                       for i in np.arange(-10, 0, 1)]
        
        concat_outputs = [np.concatenate([output[i] for output in outputs])
                          for i in range(3)]
        
        interaction_sensitivities = {key : binned_statistic(concat_outputs[0],
                                                            var,
                                                            statistic='mean',
                                                            bins=15).statistic
                                     for key, var in zip(['x',
                                                          'N',
                                                          'dNdx2'],
                                                         concat_outputs)}
        
        return interaction_sensitivities
    
    def dNdinteraction(self,
                       abundances : npt.NDArray,
                       i : int):
        
        species = abundances[:, i]
          
        tot_A = np.sum(self.interaction_matrix * species, axis=1)
        
        sort_idx = np.argsort(tot_A)
        
        sorted_tot_A = tot_A[sort_idx]
        sorted_abundances = abundances[sort_idx]
        
        dNdtotA = np.gradient(sorted_abundances, sorted_tot_A)**2
        
        return sorted_tot_A, sorted_abundances, dNdtotA
            
###########################################################################################################


# %%

def max_le(community : Union["SL_CRM", "SL_SI_CRM", "SL_TL_CRM", "ES_CRM",
                             "Hybrid_CRM",
                             "eLV_SL", "eLV_ES", "gLV"],
           initial_conditions : npt.NDArray,
           T : float = 100,
           perturbation : float = 1e-8):

    match type(community).__name__:

        case glv if glv in ["eLV_SL", "eLV_ES", "gLV"]:
            
            original_traj, perturbed_traj = trajectory_LV(community,
                                                          initial_conditions,
                                                          T,
                                                          perturbation)
            
        case CRM if CRM in ["SL_CRM", "SL_SI_CRM", "SL_GenericResource_CRM",
                                    "ES_CRM", "Hybrid_CRM", "MiCRM", "LB_CRM"]:
            
            original_traj, perturbed_traj = trajectory(community,
                                                       initial_conditions,
                                                       T,
                                                       perturbation)
            
        case "SL_TL_CRM":
            
            original_traj, perturbed_traj = \
                trajectory_multi_trophic(community,
                                         initial_conditions,
                                         T,
                                         perturbation)
    
    try:
        
        # Calculated the new separation between the original and perturbated trajectory (d1)
        separation = np.log(np.linalg.norm(perturbed_traj.y - original_traj.y,
                                           axis=0))
   
        separation_grad_abs = np.abs(np.gradient(separation,
                                                 perturbed_traj.t))
        
        max_lyapunov_exponent = calculate_max_le(original_traj, perturbed_traj,
                                                 separation, separation_grad_abs)
        
    except (IndexError, ValueError, TypeError):
        
        max_lyapunov_exponent = np.nan
    
    return max_lyapunov_exponent

############

def trajectory(community : Union["SL_CRM", "SL_SI_CRM", "ES_CRM"],
               initial_conditions : npt.NDArray,
               T : float,
               perturbation : float):

    # Set initial conditions of the original and perturbated trajectory
    original_conditions = deepcopy(initial_conditions)
    
    perturbed_conditions = deepcopy(initial_conditions)
    perturbed_conditions += perturbation * np.ones(len(perturbed_conditions)) #np.random.uniform(-1, 1, len(perturbed_conditions))
    
    # Simulate the original community trajectory for time = T
    original_traj = community.simulate_community(T, 1, init_cond_func='user-supplied',
                                                 assign = False,
                                                 initial_conditions = 
                                                 [original_conditions[:community.no_species],
                                                 original_conditions[community.no_species:]])
    # Simulate the perturbated community trajectory for time = T
    perturbed_traj = community.simulate_community(T, 1, init_cond_func='user-supplied',
                                                  assign = False,
                                                  initial_conditions = 
                                                  [perturbed_conditions[:community.no_species],
                                                   perturbed_conditions[community.no_species:]])
    
    return original_traj[0], perturbed_traj[0]

#############

def trajectory_multi_trophic(community : "SL_TL_CRM",
                             initial_conditions : npt.NDArray,
                             T : float,
                             perturbation : float):

    # Set initial conditions of the original and perturbated trajectory
    original_conditions = deepcopy(initial_conditions)

    perturbed_conditions = deepcopy(initial_conditions)
    perturbed_conditions += perturbation * np.ones(len(perturbed_conditions)) #np.random.uniform(-1, 1, len(perturbed_conditions))
    
    # 
    
    pool_idx = np.append(0, np.cumsum(community.pool_sizes))
    supplied_oc = [original_conditions[pool_idx[i] : pool_idx[i+1]]
                   for i in range(len(pool_idx) - 1)]
    
    supplied_perturb = [perturbed_conditions[pool_idx[i] : pool_idx[i+1]]
                        for i in range(len(pool_idx) - 1)]
    
    # Simulate the original community trajectory for time = T
    original_traj = community.simulate_community(T, 1, init_cond_func='user-supplied',
                                                 assign = False,
                                                 initial_conditions = 
                                                 supplied_oc)
    # Simulate the perturbated community trajectory for time = T
    perturbed_traj = community.simulate_community(T,
                                                  1,
                                                  init_cond_func='user-supplied',
                                                  assign = False,
                                                  initial_conditions = 
                                                  supplied_perturb)
    
    return original_traj[0], perturbed_traj[0]

#############
    
def trajectory_LV(community : Union["eLV_SL", "eLV_ES", "gLV"],
                  initial_conditions : npt.NDArray,
                  T : float,
                  perturbation : float):

# Set initial conditions of the original and perturbated trajectory
    original_conditions = deepcopy(initial_conditions)
    
    perturbed_conditions = deepcopy(initial_conditions)
    perturbed_conditions += perturbation * np.ones(len(perturbed_conditions))
    
    # Simulate the original community trajectory for time = T
    original_traj = community.simulate_community(T, 
                                                 1,
                                                 init_cond_func='user-supplied',
                                                 assign = False,
                                                 initial_conditions = original_conditions)
    # Simulate the perturbated community trajectory for time = T
    perturbed_traj = community.simulate_community(T, 
                                                 1,
                                                 init_cond_func='user-supplied',
                                                 assign = False,
                                                 initial_conditions = perturbed_conditions)
    
    return original_traj[0], perturbed_traj[0]

#########

def calculate_max_le(original_traj : npt.NDArray,
                     perturbed_traj : npt.NDArray,
                     separation : float,
                     separation_grad_abs : npt.NDArray):
    
    if np.all(np.convolve(separation_grad_abs,
                          np.ones(40)/40,
                          mode='valid') > 0.001) == False:
        
        final_idx = -1
    
    else: 
        
        cutoff_t = np.convolve(perturbed_traj.t,
                               np.ones(40)/40,
                               mode='valid')[np.convolve(separation_grad_abs,
                                                         np.ones(40)/40,
                                                         mode='valid') > 0.001][-1]
                                        
        final_idx = np.abs(perturbed_traj.t - cutoff_t).argmin()
                                                     
    max_lyapunov_exponent, log_offset = np.polyfit(perturbed_traj.t[10 : final_idx],
                                                   separation[10 : final_idx],
                                                   1)
    
    return max_lyapunov_exponent

# %%

def eigenspectrum(community, 
                  abundances):
    
    community_params = community.collate_parameters()
    
    jac_eval = community.jacobian(0, 
                                  abundances,
                                  *community_params)

    T, Z = schur(jac_eval, output='complex')
    eigenvalues = np.diag(T)
    
    leading_eig_idx = np.argmax(eigenvalues.real)
    leading_val = eigenvalues[leading_eig_idx]
    leading_vec = Z[:, leading_eig_idx]
    
    eigenstats = dict(eigenspectrum = eigenvalues,
                      leading_val = leading_val,
                      leading_vec = leading_vec)
    
    if (model_type := type(community).__name__) not in ["eLV_SL", "eLV_ES", "gLV"]:
        
        match model_type:
    
            case CRM if CRM in ["SL_CRM", "SL_SI_CRM", "SL_GenericResource_CRM",
                                    "ES_CRM", "Hybrid_CRM", "MiCRM", "LB_CRM"]:
                
                pool_sizes = np.concatenate([[0],
                                             np.cumsum([community.no_species,
                                                        community.no_resources])])

            case "SL_TL_CRM":
                
                pool_sizes = np.concatenate([[0],
                                             np.cumsum(community.pool_sizes)])
                
        mag_ratios = pool_vec_magnitude(leading_vec,
                                        pool_sizes)
        
        eigenstats["magnitude_ratios"] = mag_ratios
                
    return eigenstats

# %%

def pool_vec_magnitude(vector,
                       pool_sizes):
    
    def pool_vec(vector,
                 pool_idx):
        
        subvec = np.zeros(len(vector))
        subvec[pool_idx[0] : pool_idx[1]] = np.abs(vector[pool_idx[0] : pool_idx[1]]) # .real
        
        return subvec
    
    def mag_ratio(x, y):
        
        return x/(x + y + 1e-15)
    
    subvectors = np.vstack([pool_vec(vector,
                                     [pool_sizes[i],
                                      pool_sizes[i+1]])
                            for i in range(len(pool_sizes) - 1)])
    
    subvector_magnitude = np.linalg.vector_norm(subvectors,
                                                axis = 1)
    
    sv_mg_x, sv_mg_y = np.meshgrid(subvector_magnitude, 
                                   subvector_magnitude)
    
    mag_ratios = mag_ratio(sv_mg_x,
                           sv_mg_y)
    
    mag_ratios_dict = dict(species = mag_ratios[1, 0],
                           resources = mag_ratios[0, 1])
    
    return mag_ratios_dict



# %%

def dynamical_stats(community,
                    max_les,
                    timewindow : list[int] = [150, -1]):

    '''
    max_les : array, one per simulation in community.ODE_sols.
        Maximum Lyapunov exponent of each simulation, from max_le().
        Computed outside this function. A simulation is "settled" if its
        exponent is negative; NaN counts as unsettled.

    Returns a list with one dict (row) per simulation, in the order of
    community.ODE_sols, ready for pd.DataFrame(rows).

    Per-simulation columns:
        simulation, max_le, settled, fixed_state (cluster label of settled
        simulations, NaN if unsettled), temporal_stability (mean CV over
        time, averaged over species and resources), community_turnover,
        distance_between_sims (mean distance to every other simulation),
        phiR_cum, phiN_cum
    Community-level columns (same value repeated on every row):
        frac_unsettled, n_fixed_states, p_different
    '''

    abundances = [sol.y[:, timewindow[0]:timewindow[1]].T
                  for sol in community.ODE_sols]

    n_sims = len(abundances)
    max_les = np.asarray(max_les, dtype=float)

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
                                             max_les,
                                             abundances,
                                             community.no_species)

    fixed_state_labels = fixed_point_stats.pop('fixed_state_labels')

    cumulative_diversity = total_community_diversity(community.no_resources,
                                                     abundances)

    rows = [dict(simulation = i,
                 max_le = max_les[i],
                 settled = bool(max_les[i] < 0),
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
                         max_les,
                         abundances,
                         S,
                         c_state = 0.5,
                         survival_threshold = 1e-4):

    '''

    Stage 1: a simulation is "settled" (at a stable fixed point) if its
    maximum Lyapunov exponent is negative, and "unsettled" otherwise
    (including NaN exponents).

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

    settled = max_les < 0
    unsettled = ~settled
    n_settled = settled.sum()
    p_different = np.nan
    fixed_state_labels = np.full(len(max_les), np.nan)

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
    
#def cosine_distance_matrix(arrays):
    
#    n = len(arrays)
#    indices_i, indices_j = np.triu_indices(n) #,
                                           #k=1)

#    distance_vals = np.array([mean_cosine_distance(arrays[i],
#                                                   arrays[j])
#                              for i, j in zip(indices_i,
#                                              indices_j)])

#    distances = np.zeros((n, n))
#    distances[indices_i, indices_j] = distance_vals
#    distances[indices_j, indices_i] = distance_vals  
    
#    return distances 

#def n_community_states(dist_sims,
#                       method="naive"):
     
#    match method:
        
#        case "naive":
            
#            unique_states = len(np.unique(np.round(dist_sims,
#                                                   1),
#                                          axis=0))
        
#        case "cluster":
            
#            Z = linkage(squareform(dist_sims,
#                                   checks=False),
#                        method='average')
            
#            labels = fcluster(Z,
#                              t=0.2,
#                              criterion='distance')
#            unique_states = len(np.unique(labels))
    
#    return unique_states
