# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 12:22:35 2026

@author: jamil
"""


import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# %%

HERE = Path(__file__).resolve()

REPO_ROOT = HERE.parents[2]               # repo root
REPO_DATA_ROOT = HERE.parents[3]

DATA_DIR = "C:/Users/jamil/Documents/PhD/Data/resource_diversity_stability/simulations/M_vs_mu_c"
SAVE_DATA_DIR = "C:/Users/jamil/Documents/PhD/Data/resource_diversity_stability/simulations/M_vs_mu_c_rename"

sys.path.insert(0, str(REPO_ROOT / "external_resource_stability"))
from complete_simulation_functions_cluster import pickle_dump

# %%

def rename_files():
    
    def rename_file_by_mu_c(file):
        
        CRM_communities = pd.read_pickle(file)
        
        M = CRM_communities[0].no_resources
        mu_c = np.round(CRM_communities[0].mu_c * M, 4)
        
        new_filename = f"simulations_{M}_{mu_c}.pkl"
        
        pickle_dump(SAVE_DATA_DIR + "/" + new_filename,
                    CRM_communities)
        
    if not os.path.exists(SAVE_DATA_DIR):
        
        os.makedirs(SAVE_DATA_DIR,
                    exist_ok=True)
    
    filenames = os.listdir(DATA_DIR)
    
    for filename in filenames:
        
        rename_file_by_mu_c(DATA_DIR + "/" + filename)
        
rename_files()
