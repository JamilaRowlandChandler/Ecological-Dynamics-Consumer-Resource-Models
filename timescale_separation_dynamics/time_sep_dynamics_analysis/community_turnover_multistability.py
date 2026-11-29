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

# %%

HERE = Path(__file__).resolve()

ANALYSIS_DIR = HERE.parents[0]            # time_sep_dynamics_analysis
TIMESCALE_DIR = HERE.parents[1]            # timescale_separation_dynamics
REPO_ROOT = HERE.parents[2]               # repo root
REPO_DATA_ROOT = HERE.parents[3]

DATA_DIR = str(REPO_DATA_ROOT / "data")
SAVE_DATA_DIR =str(REPO_DATA_ROOT / "data" / "timescale_sep_dynamics")

sys.path.insert(0, str(REPO_ROOT / "consumer_resource_modules"))
from models import Consumer_Resource_Model
from community_level_properties import dynamical_stats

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
                                  epsilons : Union[list[float], npt.NDArray]):
    
    base_parameters = extract_parameters(base_community)
    
    parameters_sep_by_eps = [separate_timescales(base_parameters,
                                                 epsilon)
                             for epsilon in epsilons]
    
    return parameters_sep_by_eps

# %%

def timescale_dynamics(parameters : dict,
                       fast_variable : Literal["resources",
                                               "species"],
                       n_states : int = 25) -> any:
    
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
    
    #community.simulate_community(t_end = 7000,
    #                             no_init_cond = n_states)
    
    dynamical_statistics = dynamical_stats(community)
    
    return dict(M = M,
                epsilon = epsilon) | dynamical_statistics


def timescale_dynamics_safe(parameters,
                            fast_variable,
                            timeout=600,
                            n_states=25):

    base = dict(M=parameters['no_resources'], epsilon=parameters['epsilon'])
    
    stat_keys = ['community_turnover',
                 'distance_between_sims',
                 'n_unique_states',
                 'mean_phiR_cum',
                 'mean_phiN_cum']


    try:
        with time_limit(timeout):
            
            result = timescale_dynamics(parameters,
                                        fast_variable,
                                        n_states)

        return base | result

    except SimulationTimeout:
        status = 'timeout'

    except SimulationError:
        status = 'solver_failed'

    except Exception as error:
        status = f'error: {type(error).__name__}'
        traceback.print_exc()

    return base | dict.fromkeys(stat_keys, np.nan)

# %%

def CRM_timescale_dynamics(CRM_directory : str,
                           epsilons,
                           resource_pool_sizes,
                           mu_c,
                           fast_variable : Literal["resources",
                                                   "species"] = "resources",
                           task_id : int = 1,
                           n_tasks : int = 1):
    
    def timescale_param_from_file(directory : str,
                                  epsilons : npt.NDArray):
        
        # read in consumer-resource model (CRM) communities
        CRM_communities = pd.read_pickle(directory)
        
        parameters = np.array([separate_parameter_timescales(CRM_community,
                                                             epsilons)
                               for CRM_community in CRM_communities]).flatten()
        
        return parameters
    
    ###################################################################################
    
    full_CRM_directory = DATA_DIR + "/" + CRM_directory
                                       
    # generate filenames based on mu_c
    filenames = ["simulations_" + \
                 str(M) + "_" + str(np.round(mu_c/M, 4))
                 for M in resource_pool_sizes]
        
    parameters = np.concatenate([timescale_param_from_file(full_CRM_directory + "/" + filename + ".pkl",
                                                           epsilons)
                                 for filename in filenames])
    
    parameters_chunk = parameters[task_id - 1::n_tasks]
                    
    dynamics_list = [timescale_dynamics_safe(parm_chunk,
                                             fast_variable)
                     for parm_chunk in tqdm(parameters_chunk,
                                            leave = True,
                                            position = 0,
                                            total = len(parameters_chunk))]
    
    dynamics_df = pd.DataFrame(dynamics_list)
    
    if not os.path.exists(SAVE_DATA_DIR):
        
        os.makedirs(SAVE_DATA_DIR,
                    exist_ok=True)
    
    dynamics_df.to_csv(SAVE_DATA_DIR + f"/simulations_{task_id}.csv")
    
# %%

if __name__ == "__main__":
    
    task_id = int(sys.argv[1])
    n_tasks = int(sys.argv[2])

    epsilons = 10.0**np.array([-5.0, 1.0])
    
    dynamics = CRM_timescale_dynamics(CRM_directory = "resource_diversity_stability/M_vs_mu_c",
                                      epsilons = epsilons,
                                      resource_pool_sizes = np.arange(50, 275, 25),
                                      mu_c = 145,
                                      task_id = task_id,
                                      n_tasks = n_tasks)
