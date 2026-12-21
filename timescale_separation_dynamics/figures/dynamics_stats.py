# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 12:59:36 2026

@author: jamil
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_rgb
import seaborn as sns
import os

# %%

DATA_DIR = "C:/Users/jamil/Documents/PhD/Data/timescale_separation/turnover_multistability_2/"

# %%

df = pd.concat(pd.read_csv(DATA_DIR + filename)
               for filename in os.listdir(DATA_DIR))

df['log10_epsilon_r'] = np.round(np.log10(df['epsilon_r']), 7)

# whether each community has < 1 or > 1 fixed points (the rest have exactly 1), 
# repeated for each of its simulations. NaN if the community timed out.
has_data = df['n_fixed_states'].notna()
df['below_1_fixed_point'] = (df['n_fixed_states'] == 0).astype(float).where(has_data)
df['above_1_fixed_point'] = (df['n_fixed_states'] > 1).astype(float).where(has_data)

# %%

# statistics to plot, and their colour bar titles
STATS = {'temporal_stability' : "abundance fluctuations\n(coefficient of variation)",
         'community_turnover' : "community turnover\nwithin simulations",
         'frac_unsettled' : "fraction of simulations\nthat did not settle",
         'distance_between_sims' : "compositional distance\nbetween simulations",
         'p_different' : "P(two settled simulations\nare in different states)",
         'regimes' : ""}       # labelled by REGIMES

# 'regimes' overlays the fractions of communities with < 1 and > 1 fixed points,
# {column : (colour bar title, colour)}. Colours go from transparent (0) to opaque (1)
REGIMES = {'below_1_fixed_point' : ("fraction of communities\nwith < 1 fixed point",
                                    "#0050ff"),
           'above_1_fixed_point' : ("fraction of communities\nwith > 1 fixed point",
                                    "#ff1414")}

# colour map for each statistic, from a dark colour (low) to white (high), except
# n_fixed_states (blue < 1, white = 1, red > 1)
CMAPS = {'temporal_stability' : "Greens_r",
         'community_turnover' : "Blues_r",
         'frac_unsettled' : "Oranges_r",
         'distance_between_sims' : "Purples_r",
         'n_fixed_states' : "RdBu_r",
         'p_different' : "RdPu_r"}

# value at the middle (white) of the colour map, for diverging colour maps
CENTRES = {'n_fixed_states' : 1}

# values within +/- this distance of the centre are also white
WHITE_WIDTHS = {'n_fixed_states' : 0.1}

# %%

def mask_function(x, mu_c = 145.0, max_M = 250):
    
    return (x['mu_c'] == mu_c) & (x['M'] <= max_M)

def widen_white(cmap, norm, width):
    
    # stretch the middle colour of a diverging colour map over
    # norm.vcenter +/- width, squeezing the gradients on either side
    lower, upper = norm([norm.vcenter - width, norm.vcenter + width])
    
    positions = np.interp(np.linspace(0, 1, 1024),
                          [0, lower, upper, 1],
                          [0, 0.5, 0.5, 1])
    
    return LinearSegmentedColormap.from_list("wide_white",
                                             plt.get_cmap(cmap)(positions),
                                             N=1024)

def transparent_cmap(colour):
    
    # opacity increases from 0 to 1, NaNs are grey
    cmap = LinearSegmentedColormap.from_list("transparent",
                                             [(*to_rgb(colour), 0),
                                              (*to_rgb(colour), 1)])
    
    return cmap.with_extremes(bad="grey")

def dynamic_stats(df, 
                  values,
                  mask = None,
                  cmaps = CMAPS,
                  n_cols = 3,
                  min_communities = 10):
    
    '''
    
    Heatmap(s) of dynamical statistics, averaged over communities (and 
    simulations), for resource pool size (M) vs timescale separation. 
    Each statistic has its own colour scale, starting from 0. Grey cells
    have data from fewer than min_communities communities (e.g. because the
    others timed out).
    
    Parameters
    ----------
    df : pd.DataFrame
        One row per simulation.
    values : list of str
        Columns of df to plot, one panel each. 'regimes' plots the fractions of 
        communities with < 1 and > 1 fixed points on top of each other.
    mask : boolean pd.Series, optional
        Rows of df to plot. The default is mask_function(df).
    cmaps : dict, optional
        Colour map for each statistic, {column : cmap}. Statistics that aren't
        in the dictionary use "Greens_r". The default is CMAPS.
    n_cols : int, optional
        Maximum number of panels per row.
    min_communities : int, optional
        Minimum number of communities needed to plot a cell. The default is 10.
    
    Returns
    -------
    fig, axs
    
    '''
    
    if mask is None:
        
        mask = mask_function(df)
    
    def make_table(value):
        
        table = pd.pivot_table(df[mask],
                               columns="M",
                               index="log10_epsilon_r",
                               values=value,
                               aggfunc="mean")
        
        # number of communities (idx) with data for this statistic, which excludes
        # communities that timed out
        n_communities = pd.pivot_table(df[mask].dropna(subset=[value]),
                                       columns="M",
                                       index="log10_epsilon_r",
                                       values="idx",
                                       aggfunc="nunique")
        
        # cells with too few communities become NaN, so are greyed out
        table = table.where(n_communities >= min_communities)
        
        # label rows by the degree of timescale separation, 1/epsilon_r
        # (e.g. epsilon_r = 10^-2 is 100, epsilon_r = 1 is 1)
        table.index = [f"{np.round(10**(-log10_epsilon), 1):g}"
                       for log10_epsilon in table.index]
        
        return table
    
    def plot_layer(ax, table, cmap, norm, label):
        
        sns.heatmap(table,
                    ax=ax,
                    norm=norm,
                    cmap=cmap,
                    cbar_kws={'shrink' : 0.9,
                              'pad' : 0.03})
        
        cbar = ax.collections[-1].colorbar
        cbar.set_label(label,
                       fontsize=10)
        cbar.ax.tick_params(labelsize=8)
        cbar.outline.set(edgecolor="black", linewidth=1)
    
    def plot_regimes(ax):
        
        ax.set_facecolor("white")
        
        for column, (label, colour) in REGIMES.items():
            
            plot_layer(ax,
                       make_table(column),
                       transparent_cmap(colour),
                       Normalize(vmin=0, vmax=1),
                       label)
    
    def plot_statistic(ax, value):
        
        table = make_table(value)
        vmax = np.nanmax(table)
        cmap = cmaps.get(value, "Greens_r")
        
        if value in CENTRES:
            
            # 0 to centre and centre to vmax each span half of the colour map
            # (vmax must be larger than the centre)
            centre = CENTRES[value]
            norm = TwoSlopeNorm(vmin=0,
                                vcenter=centre,
                                vmax=vmax if vmax > centre else 2*centre)
            cmap = widen_white(cmap, norm, WHITE_WIDTHS.get(value, 0))
            
        else:
            
            norm = Normalize(vmin=0, vmax=vmax)
        
        ax.set_facecolor("grey")
        
        plot_layer(ax, table, cmap, norm, STATS.get(value, value))
    
    def single_plot(ax, value):
        
        if value == 'regimes':
            
            plot_regimes(ax)
            
        else:
            
            plot_statistic(ax, value)
        
        # black border
        for y in ax.get_ylim():
            
            ax.axhline(y, 0, 1, color="black", linewidth=2)
            
        for x in ax.get_xlim():
            
            ax.axvline(x, 0, 1, color="black", linewidth=2)
        
        ax.tick_params(axis="both",
                       which="both",
                       labelsize=8)
        ax.tick_params(axis="x",
                       rotation=90)
        ax.tick_params(axis="y",
                       rotation=0)
        
        # shared axis labels are added to the whole figure
        ax.set_xlabel("")
        ax.set_ylabel("")
    
    def multi_plot():
        
        n_columns = min(len(values), n_cols)
        n_rows = int(np.ceil(len(values)/n_columns))
        
        fig, axs = plt.subplots(n_rows, n_columns, 
                                figsize=(3.6*n_columns, 2.9*n_rows),
                                layout="constrained",
                                squeeze=False)
        
        for ax, value in zip(axs.flat, values):
            
            single_plot(ax, value)
        
        # hide any unused panels
        for ax in axs.flat[len(values):]:
            
            ax.set_visible(False)
        
        fig.supxlabel("resource pool size, " + r'$M$',
                      fontsize=10,
                      weight="bold")
        fig.supylabel("timescale separation, " + r'$1/\epsilon_r$',
                      fontsize=10,
                      weight="bold")
        
        return fig, axs
    
    sns.set_style('ticks')
    
    return multi_plot()

# %%

fig, axs = dynamic_stats(df, list(STATS))

plt.show()
