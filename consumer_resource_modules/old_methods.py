# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 10:42:38 2026

@author: jamil
"""

# %%
            
    def growth_consumption_rates_old(self,
                                     method : Literal['coupled by rho',
                                                      'growth function of consumption',
                                                      'consumption function of growth',
                                                      'user-supplied'],
                                     mu_c : Union[float, None],
                                     sigma_c : Union[float, None],
                                     mu_g : Union[float, None],
                                     sigma_g : Union[float, None],
                                     rho : Union[float, None] = None,
                                     consumption : Union[npt.NDArray, None] = None,
                                     growth : Union[npt.NDArray, None] = None,
                                     no_negative : bool = False):
        
        '''
        
        Parameters
        ----------
        method : str
            Type of method used to generate growth and consumption rates.
            Options are:
                'coupled by rho' - growth and consumption linear functions,
                coupled by a parameter rho that controls their reciprocity
                See Blumenthal et al., 2024 for details.
                
                'growth function of consumption' - growth and consumtion are coupled
                by a yield conversion factor. consumption rates = c, growth = g*c,
                therefore mu_c and sigma_c are the mean and std. dev. in consumption,
                and mu_g and sigma_g are the mean and std. dev. in yield conversion.
                
                'consumption function of growth' - growth and consumtion are coupled
                by a yield conversion factor. consumption rates = gc, growth = g,
                therefore mu_c and sigma_c are the mean and std. dev. in yield conversion,
                and mu_g and sigma_g are the mean and std. dev. in growth.
                
                'user supplied' - supply your own growth and consumption rates.
                If used, mu_c, sigma_c, mu_g sigma_g can be set to some arbitary value or None,
                or if you know the means and std. devs. of your rates, you can
                supply them instead.
        mu_c : float
            mean of parameter that determines consumption rates.
        mu_g : float
            mean of parameter that determines growth rates.
        sigma_c : float
            standard deviation of parameter that determines consumption rates.
        sigma_g : float
            standard deviation of parameter that determines growth rates.
        **kwargs : TYPE
            DESCRIPTION.

        Returns
        -------
        None.

        '''
        
        # assign statistical properties of growth and consumption rates to object
        for name, statistic in zip(['mu_c', 'mu_g', 'sigma_c', 'sigma_g', 'rho'],
                                   [mu_c, mu_g, sigma_c, sigma_g, rho]): 
            
                setattr(self, name, statistic)

        # generate random variables for growth and consumption rates
        X_c, X_g = np.random.randn(self.no_resources, self.no_species),\
                    np.random.randn(self.no_species, self.no_resources)
                    
        if no_negative is True:
            
            X_c, X_g = np.abs(X_c), np.abs(X_g)
        
        match method:
            
            case 'coupled by rho':
                
                if hasattr(self, "rho") is True:
                    
                    self.consumption = self.mu_c + self.sigma_c*X_c
                    self.growth = self.mu_g + self.sigma_g*(self.rho*X_c.T + np.sqrt(1 - self.rho**2)*X_g)
                
                else:
                    
                    raise Exception('Please supply a value for rho.\n' + \
                                    '(In growth_consumption_method(), add a rho = x argument.)')
                
            case 'growth function of consumption':
                
                self.consumption = self.mu_c + self.sigma_c*X_c
                self.rue = self.mu_g + self.sigma_g*X_g
                
                self.growth = self.rue * self.consumption.T
            
            case 'consumption function of growth':
            
                self.growth = self.mu_g + self.sigma_g*X_g
                self.rue = self.mu_c + self.sigma_c*X_c
                    
                self.consumption = self.rue * self.growth.T
                
            case 'user-supplied':
                
                if consumption is not None and growth is not None:
                    
                    self.consumption = consumption
                    self.growth = growth 
                    
                else: 
                        
                    raise Exception('Please supply your growth or consumption rates.\n'
                                    '(In growth_consumption_method(), add the arguments ' 
                                    'consumption = <some np.array>, growth = <some np.array>')
                    
            case _:
                
                raise Exception('You have not selected an exisiting method.\n' + \
                      'Please chose from either "coupled by rho", ' + \
                          '"growth function of consumption", ' + \
                              '"consumption function of growth", or ' + \
                                  '"user-supplied".')
                    
    def growth_consumption_rates_noneg(self,
                                 method : Literal['coupled by rho',
                                                  'growth function of consumption',
                                                  'consumption function of growth',
                                                  'user supplied'],
                                 mu_c : float,
                                 sigma_c : float,
                                 mu_g : float,
                                 sigma_g : float,
                                 conserve_mass : bool = False):
        
        # assign statistical properties of growth and consumption rates to object
        for name, statistic in zip(['mu_c', 'mu_g', 'sigma_c', 'sigma_g'],
                                   [mu_c, mu_g, sigma_c, sigma_g]): 
            
            setattr(self, name, statistic)
            
        # generate random variables for growth and consumption rates
        X_c = np.random.gamma(shape = (self.mu_c/self.sigma_c)**2,
                              scale = (self.sigma_c)**2/self.mu_c, 
                              size = (self.no_resources, self.no_species))
        
        X_g = np.random.gamma(shape = (self.mu_g/self.sigma_g)**2,
                              scale = (self.sigma_g/self.mu_g)**2, 
                              size = (self.no_species, self.no_resources))
            
        match method:
            
            case 'growth function of consumption':
                 
                 self.consumption = X_c
                 self.rue = X_g
                 
                 self.growth = self.rue * self.consumption.T
                 
# %%

#####################################################################

# %%


def max_le_2(community : Union["SL_CRM", "SL_SI_CRM", "ES_CRM"],
             T : float,
             initial_conditions : npt.NDArray,
             separation : float = 1e-9,
             dt : float = 1):
    
    '''
    
    Calculate the average maximum lyapunov exponent for a community.
    See Sprott (1997, revised 2015) 'Numerical Calculation of Largest Lyapunov Exponent' 
    for more details.
    
    Protocol:
        (1) Extract initial species abundances from a simulation of lineage dynamics.
        (2) Simulate community dynamics from aforementioned initial abundances for time = dt.
        (3) Select an extant species, and perturbate its initial species abundance by separation.
            Simulate community dynamics for time = dt.
        (4) Measure the new degree of separation between the original trajectory and the
            perturbated trajectory. This is d1:
                d1 = [(N_1 - N_(1,perturbated))^2 + (N_2 - N_(2,perturbated))^2 + ...]
        (5) Estimate the max. lyapunov exponent = (1/dt)*ln(|d1/separation|).
        (6) Reset the perturbated trajectories species abundaces so that the 
            original and perturbated trajectory are 'separation' apart:
                x_normalised = x_end + (separation/d1)*(x_(perturbated,end)-x_end).
        (7) Repeat steps 2, 4-6 n times, then calculate the average max. lyapunov exponent.
    
    Parameters
    ----------
    community : object of the Consumer_Resource_Model class
        community, for which the max. le is being calculated
    T : float
        the max. time the max. lyapunov exponent is calculated over
        No. iteractions = T/dt
    initial_conditions : np.ndarray
        the initial abundances/community composition to start calculating the max. le from
    separation : float
        the amount a community is perturbated. The default is 1e-9.
    dt : float, optional
    
    Returns
    -------
    max_lyapunov_exponent : float
        The average maximum lyapunov exponent calculate over T.
    
    '''
    
    # Initialise list of max. lyapunov exponents
    log_d1d0 = []
    
    # Set initial conditions as population abundances at the end of lineage simulations
    
    # Set initial conditions of the original and perturbated trajectory
    original_conditions = deepcopy(initial_conditions)
    
    perturbed_conditions = deepcopy(initial_conditions)
    perturbed_conditions += separation/len(perturbed_conditions)
    
    current_time = 0
    
    # set max. and min. amounts trajectories can separate before the function stops
    separation_dt = separation
    separation_min = 1e-3 * separation
    separation_max = 1e3 * separation
    
    for n in range(int(np.round(T/dt))):
        
        if separation_dt > separation_min and separation_dt < separation_max:
            
            # Simulate the original community trajectory for time = dt
            simulation1 = community.simulate_community(dt, 1, init_cond_func='user supplied',
                                                         assign = False,
                                                         user_supplied_init_cond = 
                                                         {'species' : original_conditions[:community.no_species],
                                                          'resources' : original_conditions[community.no_species:]})
            # Simulate the perturbated community trajectory for time = dt
            simulation2 = community.simulate_community(dt, 1, init_cond_func='user supplied',
                                                         assign = False,
                                                         user_supplied_init_cond = 
                                                         {'species' : perturbed_conditions[:community.no_species],
                                                          'resources' : perturbed_conditions[community.no_species:]})
            
            # Get species abundances at the end of simulation from the original and perturbed trajectories
            final_dynamics1 = simulation1[0].y[:,-1]
            final_dynamics2 = simulation2[0].y[:,-1]
            
            # Calculated the new separation between the original and perturbated trajectory (d1)
            separation_dt = np.sqrt(np.sum((final_dynamics1 - final_dynamics2)**2))
            
            # Calculate the max. lyapunov exponent
            log_d1d0.append(np.log(separation_dt/(separation)))
            
            # Reset the original trajectory's species abundances to the species abundances at dt.
            original_conditions = final_dynamics1
             
            # Reset the perturbated trajectory's species abundances so that the original
            #    and perturbated community are 'separation' apart.
            perturbed_conditions = final_dynamics1 + \
                (final_dynamics2 - final_dynamics1)*(separation/separation_dt)
                
            current_time += dt
            
        else:
            
            break
        
    # Calculate average max. lyapunov exponent
    max_lyapunov_exponent = (1/(current_time)) * np.sum(np.array(log_d1d0))
    
    return max_lyapunov_exponent

##########################################################################

    
    
    
    
    
    
    