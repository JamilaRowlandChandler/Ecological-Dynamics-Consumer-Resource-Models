# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 12:59:36 2026

@author: jamil
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import os 
import sys

# %%

DATA_DIR = "C:/Users/jamil/Documents/PhD/Data/timescale_separation/turnover_multistability_2/"

# %%

df = pd.concat(pd.read_csv(DATA_DIR + filename)
               for filename in os.listdir(DATA_DIR))

df['log10_epsilon_r'] = np.round(np.log10(df['epsilon_r']), 7)

# %%

def mask_function(x):
    
    return x['mu_c'] == 145.0

def dynamic_stats(df, 
                  values,
                  mask = mask_function(df)):
    
    def single_plot(table,
                    cmap="Greens_r"):
        
        sns.heatmap(table,
                    vmin=0, 
                    vmax=np.max(table),
                    cmap=cmap)
        
        ax.tick_params(axis="both",
                       which="both",
                       labelsize=8)
        ax.tick_params(axis="y",
                       rotation=0)
        
        ax.set_xlabel("resource pool size, " + r'$M$',
                      fontsize=10,
                      weight="bold")
        
        
        ax.set_ylabel("timescale separation",
                      fontsize=10,
                      weight="bold")
        
        
    
    def multi_plot():
        
        pass
    
    sns.set_style('ticks')
    
    if len(values) == 1:
        
        table = pd.pivot_table(df[mask],
                               columns="M",
                               index="log10_epsilon_r",
                               values=values,
                               aggfunc="mean")
        
        fig, ax = plt.subplots(1, 1, 
                               figsize=(3,3),
                               layout="constrained")
        
        single_plot(table)
        
    else: 
        
        tables = [pd.pivot_table(df[mask],
                               columns="M",
                               index="log10_epsilon_r",
                               values=value,
                               aggfunc="mean")
                  for value in values]
        
        multi_plot(tables)
        
    
        
    
    
    pass

# %%

mask = (df['mu_c'] == 145.0) & (df['M'] <= 250.0)

sns.set_style('ticks')

sns.heatmap(pd.pivot_table(df[mask],
                            columns="M",
                            index="log10_epsilon_r",
                            values="temporal_stability",
                            aggfunc="mean"),
            cmap="viridis",
            vmin=0,
            vmax=np.max(df[mask].groupby(["M",
                                          "log10_epsilon_r"])['temporal_stability'].apply("mean")))

plt.tick_params(axis="y", rotation=0)

plt.show()