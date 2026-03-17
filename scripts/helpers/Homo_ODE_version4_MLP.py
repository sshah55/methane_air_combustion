import cantera as ct
import numpy as np
import scipy.integrate
import pandas as pd
import csv
import torch
import time

class Homo_Reactor:
    """ The class contains the following functions:
            __init__:                   initialise parameters.
            const_V_ODE:                Output the ODE system for constant volume reaction. Capable to switch off reaction given species index.
            const_P_ODE:                Output the ODE system for constant pressure reaction. Capable to switch off energy equation. Capable to switch off reaction given species index.
            reaction_progress:          this function integrate the system from t_start to t_end
            policy I:                   policy I returns the species that can be classified as adaptive species using policy I
            find_adaptive_species:      given switch off criteria specified in __init__, this function will return switch off species, their FEATURES, and the t_end of the batch
            adaptive_reaction_progress: switch off some species in some batch
            idx_to_species:             convert species indices to species names
            species_to_idx:             convert species names to indices
            to_csv:                     output t, P, T, rho, and species concentration against time into a csv file
            track_switch_off_to_csv:    output the switch off information to a csv file
    """
    def __init__(self, gas, reactor_type, model = None, epsilon=0.1, concentration_threshold=1e-9, dt=1e-8,  matrix_threshold=0.1, relax_idx=10):
        self.gas = gas
        self.states = []
        self.reactor_type = reactor_type
        self.epsilon=epsilon
        self.dt = dt
        self.concentration_threshold = concentration_threshold
        self.matrix_threshold = matrix_threshold
        self.relax_idx = relax_idx
        self.model = model
        
        if self.reactor_type.lower() == "const_v":
            self.sys = lambda t,y: self.const_V_ODE(t, y)
            self.rho,_ = self.gas.DP
        elif self.reactor_type.lower() == "const_p":
            self.sys = lambda t,y: self.const_P_ODE(t, y, energy='on')
            self.P = self.gas.P
        elif self.reactor_type.lower() == "const_tp":
            self.sys = lambda t,y: self.const_P_ODE(t, y, energy='off')
            self.T, self.P = self.gas.TP
        else:
            raise ValueError(f"Unknown reactor type: '{reactor_type}'")
        
    def const_V_ODE(self, t, y, switch_off_species=None):
        """The ODE function decribes constant volume homogeneous reaction."""
        # State vector is [T, Y_1, Y_2, ... Y_K]
        self.gas.set_unnormalized_mass_fractions(y[1:])
        self.gas.TD = y[0], self.rho
        
        # reaction equations:
        wdot = self.gas.net_production_rates
        if switch_off_species is not None and len(switch_off_species)>0:
            wdot[switch_off_species] = 0  # handle switch off species: when there are switch off species, the n.p.r. of these species is set to be zero.
        
        dTdt = - (np.dot(self.gas.partial_molar_int_energies, wdot) /
                  (self.rho * self.gas.cv))
        dYdt = wdot * self.gas.molecular_weights / self.rho
        return np.hstack((dTdt, dYdt))
    
    def const_P_ODE(self, t, y, energy="on", switch_off_species=None):
        """The ODE function describs constant pressure homogeneous reaction.
           The 'energy' input decide if it is an isothermal reactor ('off') or an adiabatic reactor ('on')"""
        # State vector is [T, Y_1, Y_2, ... Y_K]
        self.gas.set_unnormalized_mass_fractions(y[1:])
        self.gas.TP = y[0], self.P
        rho = self.gas.density
        
        # reaction equations:
        wdot = self.gas.net_production_rates
        if switch_off_species is not None and len(switch_off_species)>0: # handle switch off species: when there are switch off species, the n.p.r. of these species is set to be zero.
            wdot[switch_off_species] = 0
            
        if energy.lower()=="off":
            dTdt = 0
        else:    
            dTdt = - (np.dot(self.gas.partial_molar_enthalpies, wdot) /
                  (rho * self.gas.cp))
        dYdt = wdot * self.gas.molecular_weights / rho
        return np.hstack((dTdt, dYdt))
    
    def reaction_progress(self, t_end, t_start=0.0, method='bdf', switch_off_species=None):
        """Integrate the ODE system from t_start to t_end with time step dt
           Choose reactor type: 'const_V', 'const_P', or 'const_TP'
           It adds a 'self.states' attribute to the class, which is a SolutionArray that stores the states at each time step.
           """
        

        # define the ODE solver
        # step 1: check if there are switch off species
        if switch_off_species is None or len(switch_off_species)==0:
            solver = scipy.integrate.ode(self.sys)
        else:
            # when there are switch off species, the ODE system needs to be redefined, s.t. the n.p.r. of the switch off species is zero. However, these new defined systems ARE NOT CLASS LEVEL ATTRIBUTES.
            if self.reactor_type.lower() == "const_v":
                sys = lambda t,y: self.const_V_ODE(t, y, switch_off_species=switch_off_species)
                solver = scipy.integrate.ode(sys)
            elif self.reactor_type.lower() == "const_p":
                sys = lambda t,y: self.const_P_ODE(t, y, switch_off_species=switch_off_species, energy='on')
                solver = scipy.integrate.ode(sys)
            elif self.reactor_type.lower() == "const_tp":
                sys = lambda t,y: self.const_P_ODE(t, y, switch_off_species=switch_off_species, energy='off')
                solver = scipy.integrate.ode(sys)
        
        # step 2: define the solver, and setup the initial conditions    
        solver.set_integrator('vode', method=method,with_jacobian=True)
        y0 = np.hstack((self.gas.T, self.gas.Y))
        solver.set_initial_value(y0, t_start)
        
        # step 3: if no states is recorded, initialise the states with the first state
        if self.states == []:
            self.states = ct.SolutionArray(self.gas, 1, extra={'t':[t_start]})
        
        # step 4: integrate the ODE system from t_start to t_end
        while solver.successful() and solver.t < t_end:

            solver.integrate(solver.t + self.dt)
            if self.reactor_type.lower() == "const_v":
                self.gas.TDY = solver.y[0], self.rho, solver.y[1:]
            elif self.reactor_type.lower() == "const_p":
                self.gas.TPY = solver.y[0], self.P, solver.y[1:]
            elif self.reactor_type.lower() == "const_tp":
                self.gas.TPY = solver.y[0], self.P, solver.y[1:]
            

            self.states.append(self.gas.state, t=solver.t)
            
        return self.states
    
    @staticmethod
    def policyI(state, concentration_threshold, epsilon, T_batch):
        ''' Policy I preserves: 1. small concentration species
                                2. species with proper concentration and have reduced n.p.r. smaller than threshold
            concentration_threshold: below which will be considered scs
            epsilon:                 explained in writeup
            T_batch:                 the time interval of a batch of reaction'''
            
        conc  = state.concentrations
        npr   = state.net_production_rates

        # -- 1.  Small-concentration species -------------------------------
        scs_idx = np.where(conc <= concentration_threshold)[0]
        scs_npr = npr[scs_idx]
        
        # -- 2.  μ (“reduced” net–production–rate) for non-SCS -------------
        mask_non_scs = np.ones_like(conc, dtype=bool)
        mask_non_scs[scs_idx] = False
        # silence divide-by-zero, invalid warnings once
        with np.errstate(divide='ignore', invalid='ignore'):
            mu_all = np.where(mask_non_scs, npr / conc, np.nan)
            
        # -- 3.  Bounds for acceptable μ -----------------------------------
        lb = -epsilon / ((1 + epsilon) * T_batch)      # lower bound
        ub =  epsilon / ((1 - epsilon) * T_batch)      # upper bound
        
        within_bounds = (mu_all >= lb) & (mu_all <= ub)
        adaptive_idx  = np.where(within_bounds)[0]
        
        # -- 4. exclude the intersection species from adaptive_idx ---------
        all_adaptive_idx = set(adaptive_idx).union(set(scs_idx))    # all adaptive species
        adaptive_idx = np.array(list(all_adaptive_idx-set(scs_idx)))  # remove the intersection species with scs
        adaptive_mu = mu_all[adaptive_idx]
        all_adaptive_idx = np.array(list(all_adaptive_idx))  # convert to numpy array
        
        return all_adaptive_idx, adaptive_idx, adaptive_mu, scs_idx, scs_npr
    
    def find_adaptive_species(self, state0, state1, step_batch=1000, matrix_threshold=1e-4):
        """
        Determines which species to switch off using two policies:
        Policy I: Based on small concentrations and slow net production rates.
        Policy II: Based on Jacobian-based contribution analysis.

        Returns:
            switch_off_idx: indices of species to switch off.
        """
        
        
        # -------- Policy I: initial switch-off candidates --------
        T_batch = step_batch * self.dt
        switch_off_idx, adaptive_idx, adaptive_mu, scs_idx, scs_npr = self.policyI(state1, self.concentration_threshold, self.epsilon, T_batch)
        
        
        # ------ sanity check: print out candidate species that passed policy I ------
        # print(f"Switch off candidates after Policy I: {species_idx_reader(state0, switch_off_idx)}")
        

        # -------- Policy II: Jacobian filtering --------
        Jacobian = state0.creation_rates_ddCi.copy()
        npr = state0.net_production_rates

        # Scale each column of Jacobian by corresponding net production rate
        Jacobian_scaled = Jacobian * npr

        # Normalize each row by its row sum (avoid div by zero)
        row_sum = Jacobian_scaled.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1  # prevent division by zero
        Jacobian_normalized = Jacobian_scaled / row_sum

        # Compute contribution matrix only for currently inactive species
        all_indices = set(range(len(state0.species_names)))
        switch_on_idx = np.array(sorted(all_indices - set(switch_off_idx)), dtype=int)
        Jacobian_reduced = Jacobian_normalized[switch_on_idx, :]
        M_ij = Jacobian_reduced[:, switch_off_idx]
        
        # -------- Refinement: remove influential species from switch_off list --------
                
        while np.any(np.sum(np.abs(M_ij), axis=1) > matrix_threshold):
            col_idx = np.unravel_index(np.argmax(np.abs(M_ij)), M_ij.shape)[1]
            back_on_idx = switch_off_idx[col_idx]
            
            # remove the species that should be switched back on
            if back_on_idx in adaptive_idx:
                drop = np.where(adaptive_idx == back_on_idx)[0][0]
                adaptive_idx = np.delete(adaptive_idx, drop)
                adaptive_mu = np.delete(adaptive_mu, drop)
                
            else:
                drop = np.where(scs_idx == back_on_idx)[0][0]
                scs_idx = np.delete(scs_idx, drop)
                scs_npr = np.delete(scs_npr, drop)
            
            switch_off_idx = np.delete(switch_off_idx, col_idx)
            M_ij = np.delete(M_ij, col_idx, axis=1)
            
        adaptive_t_end = state1.t + step_batch * self.dt
        
        return switch_off_idx, adaptive_idx, adaptive_mu, scs_idx, scs_npr, adaptive_t_end
    
    def adaptive_reaction_progress_MLP(self, t_end, wrapper, t_start=0.0, step_batch=1000, full_progress_steps=2, track_switch_off=False):
        dt = self.dt
        
        if track_switch_off:
            self.track_switch_off = {}
            batch_count = 0
            
        self.reaction_progress(t_end=t_start+dt*2, t_start=t_start)

        flag = True
        switch_off = []
        
        while self.states.t[-1] < t_end-2*dt:
            t_start_batch = self.states.t[-1]
            
            if flag:
                # Get switch_off from MLP instead of find_adaptive_species
                state = self.states[-1]
                raw_state = np.concatenate([[state.P, state.T], state.concentrations])
                switch_off = np.where(wrapper.predict(raw_state.reshape(1, -1))[0] == 1)[0]
                state = ''
                
            self.reaction_progress(t_end=np.min([t_start_batch + step_batch*dt, t_end-dt*2]),
                                t_start=t_start_batch, switch_off_species=switch_off)

            self.reaction_progress(t_end=self.states.t[-1]+dt*full_progress_steps, t_start=self.states.t[-1])

            # No relaxation check since MLP doesn't track scs/adaptive_mu
            # Just accept the batch and move on
            flag = True
            if track_switch_off:
                batch_count += 1
                switch_off_names = self.idx_to_species(self.states, switch_off)
                self.track_switch_off[f"batch{batch_count}"] = {
                    't_start': t_start_batch,
                    't_end': self.states.t[-1],
                    'switch_off_species': switch_off_names,
                }
            switch_off = []
        
        if self.states.t[-1] < t_end:
            self.reaction_progress(t_end=t_end, t_start=self.states.t[-1])

    
    def adaptive_reaction_progress_ss(self, t_end, t_start=0.0, step_batch=1000, full_progress_steps=2, track_switch_off=False, window=100):
        ss = False
        dt = self.dt
        ignited = False
        t0 = time.perf_counter()
        
        if track_switch_off:
            self.track_switch_off = {}
            batch_count = 0
            
        ## advance the reaction by two steps
        
        self.reaction_progress(t_end=t_start+dt*2, t_start=t_start)
        T_start = self.states.T[-1]
    
        ## initialise parameters for the while loop
        flag = True
        # scs = []
        # scs_npr = []
        # adaptive = []
        # adaptive_mu = []
        # switch_off = []
        ch4_idx = self.gas.species_index('CH4')
        
        ## while loop to perform batches of adaptive reaction progress
        while self.states.t[-1] < t_end-2*dt:
            t_start_batch = self.states.t[-1]  # the start time of the batch


            if self.states.T[-1] > T_start + 100 and not ignited:  # check if the reaction is ignited, if not, keep the flag True to find switch off species. Once ignited, set flag to False to keep the same switch off species for the rest of the reaction.
                ignited = True
            
            if ignited:
                dT_dt = abs(self.states.T[-1] - self.states.T[-window]) / (window * dt)
                dCH4 = abs(self.states.X[-1, ch4_idx] - self.states.X[-window, ch4_idx])
                if dT_dt < 1e4 and dCH4 < 1e-6:
                    ss = True

                    break
            
            if flag:    # start the new batch
                switch_off, adaptive, adaptive_mu, scs, scs_npr, adaptive_t_end = self.find_adaptive_species(self.states[-2], self.states[-1], step_batch=step_batch, matrix_threshold=self.matrix_threshold)
                self.reaction_progress(t_end=np.min([adaptive_t_end, t_end-dt*2]),t_start=t_start_batch, switch_off_species=switch_off)
            else: # the previous evaluation of the switch off species will be modified
                self.reaction_progress(t_end=np.min([adaptive_t_end, t_end-dt*2]),t_start=t_start_batch, switch_off_species=switch_off)
            
            ## advance the reaction by 'full_progress_steps' steps, evaluate the switch off species. See if it needs to go back and re-evaluate or go to the next batch
            self.reaction_progress(t_end=self.states.t[-1]+dt*full_progress_steps, t_start=self.states.t[-1])  
            scs_npr_current = self.states[-1].net_production_rates[scs]
            with np.errstate(divide='ignore', invalid='ignore'):    # avoid division by zero
                adaptive_mu_current = np.divide(self.states[-1].net_production_rates[adaptive], self.states[-1].concentrations[adaptive])
                adaptive_mu_current = np.nan_to_num(adaptive_mu_current, nan=0.0)

            mask_scs = np.abs(scs_npr_current) > self.relax_idx*np.abs(scs_npr)
            scs_remove = np.where(mask_scs)[0]
            mask_adaptive = np.abs(adaptive_mu_current) > self.relax_idx*np.abs(adaptive_mu)
            adaptive_remove = np.where(mask_adaptive)[0]
            
            if len(scs_remove) > 0 or len(adaptive_remove) > 0:
                flag = False
                scs = np.delete(scs, scs_remove)
                scs_npr = np.delete(scs_npr, scs_remove)
                adaptive = np.delete(adaptive, adaptive_remove)
                adaptive_mu = np.delete(adaptive_mu, adaptive_remove)
                switch_off = np.delete(np.delete(switch_off, scs_remove), adaptive_remove)
            else:
                flag = True
                if track_switch_off:
                    batch_count += 1
                    switch_off_names = self.idx_to_species(self.states, switch_off)

                    self.track_switch_off[f"batch{batch_count}"] = {
                        't_start': t_start_batch,
                        't_end': self.states.t[-1],
                        'switch_off_species': switch_off_names,
                    }
                scs = []
                scs_npr = []
                adaptive = []
                adaptive_mu = []
                switch_off = []

            if self.states.t[-1] > t_end*0.8:
                if not ignited:
                    t_end = t_end*1.5
                    print(self.states.T[-1] - T_start)
                    print("extended t_end to ", t_end)
                    print("Wall time so far: ", time.perf_counter() - t0)
            if t_end > 0.5:
                print("Warning: t_end is very large, the simulation may take a long time to finish.")
                break
        
        # after the while loop, if self.states.t[-1]  t_end, advance the reaction to t_end
        if ss:
            print(f"Steady state reached at t={self.states.t[-1]:.4e}s, T={self.states.T[-1]:.1f}K, CH4={self.states.X[-1, ch4_idx]:.3e}")
        # elif self.states.t[-1] < t_end:
            # self.reaction_progress(t_end=t_end, t_start=self.states.t[-1])
    
    @staticmethod
    def idx_to_species(states, idx):
        """Convert species indices to species names."""
        return [states.species_names[i] for i in idx]
    
    @staticmethod
    def species_to_idx(states, species):
        """Convert species names to indices."""
        species = np.array(species)
        state_species = np.array(states.species_names)
        return [np.where(state_species == s)[0][0] for s in species]
    
    def to_csv(self, filename):
        """ Save the states to a csv file."""
        concentrations = np.array(self.states.concentrations)
        species_output = np.char.add(self.states.species_names, " [kmol/m^3]")
        titles = np.hstack((['t [s]', 'P [Pa]', 'T [K]', 'rho [kg/m^3]'], species_output))
        t = np.array(self.states.t).reshape(-1,1)
        P = np.array(self.states.P).reshape(-1, 1)
        T = np.array(self.states.T).reshape(-1, 1)
        rho = np.array(self.states.D).reshape(-1, 1)
        data = np.hstack((t, P, T, rho, concentrations))
        df = pd.DataFrame(data, columns=titles)
        df.to_csv(filename, index=False)
        
    def track_switch_off_to_csv(self, filename="switch_off_summary.csv"):
        """ Save the switch off information to a csv file."""
        
        # 1️⃣ Find max number of species across all batches
        max_species = max(len(v['switch_off_species']) for v in self.track_switch_off.values())
        header = ['batch', 't_start', 't_end'] + [f'species_{i+1}' for i in range(max_species)]
        
        # 3️⃣ Convert dictionary into rows
        rows = []
        for batch_name, info in self.track_switch_off.items():
            species_list = info['switch_off_species']
            # Pad with "" so all rows have equal length
            species_padded = species_list + [""] * (max_species - len(species_list))
            row = [batch_name, info['t_start'], info['t_end']] + species_padded
            rows.append(row)

        # 4️⃣ Write to CSV
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)   
    
    def track_switch_on_to_csv(self, filename="switch_on_summary.csv"):
        """ Save the switch on information to a csv file."""
        
        # deep copy the track switch off dictionary
        import copy
        all_species = set(self.states.species_names)
        track_switch_on = copy.deepcopy(self.track_switch_off)
        for key, value in track_switch_on.items():
            switch_off_species = set(value['switch_off_species'])
            del value['switch_off_species']
            switch_on_species  = list(all_species - switch_off_species)
            track_switch_on[key]["switch_on_species"] = switch_on_species
            track_switch_on[key]["num_switch_on"] = len(switch_on_species)
        
        # 1️⃣ Find max number of species across all batches
        max_species = max(len(v['switch_on_species']) for v in track_switch_on.values())
        header = ['batch', 't_start', 't_end', 'num_switch_on'] + [f'species_{i+1}' for i in range(max_species)]
            
        # 3️⃣ Convert dictionary into rows
        rows = []
        for batch_name, info in track_switch_on.items():
            species_list = info['switch_on_species']
            num_switch_on = info.get('num_switch_on', len(species_list))  # fallback if missing
            # Pad with "" so all rows have equal length
            species_padded = species_list + [""] * (max_species - len(species_list))
            row = [batch_name, info['t_start'], info['t_end'], num_switch_on] + species_padded
            rows.append(row)
        
        # 4️⃣ Write to CSV
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows) 


## -- example usage ----------
# # scheme = "FFCM2.yaml"
# # scheme = 'FFCM1_21.yaml'
# scheme = 'FFCM2_26.yaml'
# gas = ct.Solution(scheme)
# T = 1700
# P = 1 * ct.one_atm
# phi = 1
# X = f"CH4: {phi: .3f}, O2:{2: .3f}, N2:{2*3.76: .3f}"
# reactor_type = 'const_P'
# t_end = 7e-4
# dt = 1e-8
# gas.TPX = T, P, X  # FFCM II

# # create object
# reactor = Homo_Reactor(gas, reactor_type, epsilon=0.01, 
#                        concentration_threshold=1e-11, matrix_threshold=0.1, relax_idx=5)

# ## ---------- adaptive model ----------
# # reactor.adaptive_reaction_progress(t_end, step_batch=1000, full_progress_steps=10, track_switch_off=True)
# # reactor.to_csv('adaptive/1400/9_concentration.csv')
# # reactor.track_switch_off_to_csv('adaptive/1400/9_switch_off.csv')
# ## ---------- full model ----------
# reactor.reaction_progress(t_end=t_end)
# reactor.to_csv('26_species_concentration.csv')
