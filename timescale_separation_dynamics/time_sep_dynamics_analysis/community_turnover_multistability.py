# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 12:24:35 2026

@author: jamil
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import os
import sys
from tqdm import tqdm
from typing import Literal, Union
import numpy.typing as npt
from copy import deepcopy
from pathlib import Path
import signal
import traceback
from contextlib import contextmanager
from time import time

# %%

HERE = Path(__file__).resolve()

ANALYSIS_DIR = HERE.parents[0]            # time_sep_dynamics_analysis
TIMESCALE_DIR = HERE.parents[1]            # timescale_separation_dynamics
REPO_ROOT = HERE.parents[2]               # repo root
REPO_DATA_ROOT = HERE.parents[3]

DATA_DIR = str(REPO_DATA_ROOT / "data" / "timescale_separation") 
#"C:/Users/jamil/Documents/PhD/Data/timescale_separation" 
SAVE_DATA_DIR = DATA_DIR + "/turnover_multistability"

sys.path.insert(0, str(REPO_ROOT / "consumer_resource_modules"))
from models import Consumer_Resource_Model
from community_level_properties import dynamical_stats, max_le

sys.path.insert(0, str(REPO_ROOT / "external_resource_stability"))
from complete_simulation_functions_cluster import SimulationError, simulate_or_raise

# %%

class SimulationTimeout(Exception):
    pass

@contextmanager
def time_limit(seconds):

    # SIGALRM doesn't exist on Windows, so there's no timeout in local runs
    if seconds is None or not hasattr(signal, "SIGALRM"):
        yield
        return

    def handler(signum, frame):
        raise SimulationTimeout(f"exceeded {seconds} s")

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)

    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)       # cancel the alarm
        signal.signal(signal.SIGALRM, previous)
        
# %%

def extract_parameters(base_community : Literal["SL_CRM"]) -> dict:
    
    parameters = {attr : getattr(base_community, 
                                 attr, 
                                 None)
                  for attr in ['no_resources', 'mu_c', 'sigma_c',
                               'mu_g', 'sigma_g',
                               'consumption',
                               'growth',
                               'b', 'd']}
    
    return parameters

# %%

def separate_timescales(parameters : dict,
                        epsilon : float) -> dict:
    
    separated_parameters = deepcopy(parameters)
    
    separated_parameters['epsilon'] = epsilon
    
    return separated_parameters

# %%

def separate_parameter_timescales(base_community : Literal["SL_CRM"],
                                  epsilons : Union[list[float], npt.NDArray],
                                  idx : int):
    
    base_parameters = extract_parameters(base_community)
    base_parameters["idx"] = idx
    
    parameters_sep_by_eps = [separate_timescales(base_parameters,
                                                 epsilon)
                             for epsilon in epsilons]
    
    return parameters_sep_by_eps

# %%

def timescale_dynamics(parameters : dict,
                       fast_variable : Literal["resources",
                                               "species"],
                       n_states : int = 100) -> any:
      
    M = parameters['no_resources']
    
    mu_c = parameters['mu_c']
    sigma_c = parameters['sigma_c']
    mu_y = parameters['mu_g']
    sigma_y = parameters['sigma_g']
    consumption = parameters['consumption']
    growth = parameters['growth']
    
    intrinsic_resource_growth = parameters['b']
    death = parameters['d']
    
    epsilon = parameters['epsilon']
    
    community = Consumer_Resource_Model("Self-limiting resource supply",
                                        M,
                                        M)
    
    community.growth_consumption_rates('user-supplied',
                                       mu_c = mu_c,
                                       sigma_c = sigma_c,
                                       mu_g = mu_y,
                                       sigma_g = sigma_y,
                                       consumption = consumption,
                                       growth = growth)
    community.model_specific_rates(death_method = "user-supplied",
                                   death_args = {'d' : death},
                                   resource_growth_method = "user-supplied",
                                   resource_growth_args = {'b' : intrinsic_resource_growth})
    
    if fast_variable == "resources":
    
        community.timescale_separation(epsilon_r = epsilon)
        
    elif fast_variable == "species":
        
        community.timescale_separation(epsilon_s = epsilon)
        
    # run simulations from randomly generated initial abundances
    
    simulate_or_raise(community,
                      7000,
                      n_states)
    
    max_les = np.array([max_le(community,
                               sol.y[:, -1],
                               T = 1000,
                               perturbation = 1e-6)
                        for sol in community.ODE_sols])
    
    # one dict (row) per simulation, each including that simulation's max_le
    dynamical_statistics = dynamical_stats(community,
                                           max_les)

    return dynamical_statistics

# %%

def timescale_dynamics_safe(parameters,
                            fast_variable,
                            timeout=6000,
                            n_states=100):
    
    idx = parameters["idx"]
    M = parameters['no_resources']
    mu_c = parameters['mu_c']
    sigma_c = parameters['sigma_c']
    mu_y = parameters['mu_g']
    sigma_y = parameters['sigma_g']
    epsilon = parameters['epsilon']
    
    if fast_variable == "resources":
    
        epsilon_dict = dict(epsilon_r = epsilon, 
                            epsilon_s = 0.0)
        
    elif fast_variable == "species":
        
        epsilon_dict = dict(epsilon_r = 0.0, 
                            epsilon_s = epsilon)

    base = dict(idx = idx,
                M = M, 
                mu_c = np.round(mu_c * M, 4),
                sigma_c = np.round(sigma_c * np.sqrt(M), 4),
                mu_y = mu_y,
                sigma_y = sigma_y) | epsilon_dict 
    
    # columns returned by dynamical_stats, filled with NaN if the community fails
    stat_keys = ['simulation',
                 'max_le',
                 'settled',
                 'fixed_state',
                 'temporal_stability',
                 'community_turnover',
                 'distance_between_sims',
                 'phiR_cum',
                 'phiN_cum',
                 'frac_unsettled',
                 'n_fixed_states',
                 'p_different']


    try:
        with time_limit(timeout):

            result = timescale_dynamics(parameters,
                                        fast_variable,
                                        n_states)

        # one row per simulation, each tagged with the community idx and parameters
        return [base | row | dict(status = 'ok') for row in result]

    except SimulationTimeout:
        status = 'timeout'

    except SimulationError:
        status = 'solver_failed'

    except Exception as error:
        status = f'error: {type(error).__name__}'
        traceback.print_exc()

    # a single row for the failed community
    return [base | dict.fromkeys(stat_keys, np.nan) | dict(status = status)]

# %%

def CRM_timescale_dynamics(CRM_directory : str,
                           epsilons,
                           fast_variable : Literal["resources",
                                                   "species"] = "resources",
                           task_id : int = 1,
                           n_tasks : int = 1):
    
    def timescale_param_from_file(directory : str,
                                  epsilons : npt.NDArray):
        
        # read in consumer-resource model (CRM) communities
        CRM_communities = pd.read_pickle(directory)
        
        parameters = np.array([separate_parameter_timescales(CRM_community,
                                                             epsilons, 
                                                             idx)
                               for (idx, CRM_community) in enumerate(CRM_communities)]).flatten()
        
        return parameters
    
    ###################################################################################
    
    full_CRM_directory = DATA_DIR + "/" + CRM_directory
                                       
    # generate filenames based on mu_c
    filenames = sorted(f 
                       for f in os.listdir(full_CRM_directory) 
                       if f.endswith(".pkl"))
        
    parameters = np.concatenate([timescale_param_from_file(full_CRM_directory + "/" + filename,
                                                           epsilons)
                                 for filename in filenames])
    
    parameters_chunk = parameters[task_id - 1::n_tasks]
                    
    dynamics_list = [timescale_dynamics_safe(parm_chunk,
                                             fast_variable)
                     for parm_chunk in tqdm(parameters_chunk,
                                            leave = True,
                                            position = 0,
                                            total = len(parameters_chunk))]
    
    # each community gives a list of rows (one per simulation): flatten them
    dynamics_df = pd.DataFrame([row
                                for community_rows in dynamics_list
                                for row in community_rows])
    
    if not os.path.exists(SAVE_DATA_DIR):
        
        os.makedirs(SAVE_DATA_DIR,
                    exist_ok=True)
    
    dynamics_df.to_csv(SAVE_DATA_DIR + f"/simulations_{task_id}.csv")
    
# %%

if __name__ == "__main__":
    
    task_id = int(sys.argv[1])  
    n_tasks = int(sys.argv[2])

    epsilons = 10.0**np.linspace(-2.0, 0.0, 9)
    
    dynamics = CRM_timescale_dynamics(CRM_directory = "M_vs_mu_c",
                                      epsilons = epsilons,
                                      task_id = task_id,
                                      n_tasks = n_tasks)
