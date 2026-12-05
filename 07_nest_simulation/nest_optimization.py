#!/usr/bin/env python3
"""
Run actual simulations of your neural networks and visualize their real dynamics.

Based on the NEST example: 
https://nest-simulator.readthedocs.io/en/latest/auto_examples/brunel_alpha_evolution_strategies.html
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import json
import os
import csv
import nest
from scipy.io import loadmat
import scipy.special as sp
import sys
from matplotlib.patches import Ellipse, Circle
from matplotlib.patches import PathPatch
import matplotlib.patches as mpatches
from matplotlib.patheffects import withStroke
from mpl_toolkits.mplot3d import Axes3D
import pickle
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

def available_network_data(pkl_dir):
    """Find matching spike and results files for each available network."""
    pkl_dir = Path(pkl_dir)
    if not pkl_dir.is_dir():
        raise FileNotFoundError(f"Network data directory not found: {pkl_dir}")

    spiketimes_files = sorted(pkl_dir.glob("*/*_spiketimes.pkl"))
    results_files = set(pkl_dir.glob("*/*_results.pkl"))
    if not spiketimes_files and not results_files:
        raise FileNotFoundError(f"No network data files found in {pkl_dir}")

    pairs = []
    network_names = set()
    for spiketimes_file in spiketimes_files:
        network_name = spiketimes_file.name.removesuffix("_spiketimes.pkl")
        results_file = spiketimes_file.with_name(f"{network_name}_results.pkl")
        if results_file not in results_files:
            raise FileNotFoundError(f"Results file not found: {results_file}")
        if network_name in network_names:
            raise ValueError(f"Multiple data pairs found for network {network_name}")
        network_names.add(network_name)
        results_files.remove(results_file)
        pairs.append((network_name, spiketimes_file, results_file))

    if results_files:
        raise FileNotFoundError(
            f"Spiketimes file not found for results file: {min(results_files)}"
        )
    return pairs


def load_and_process_network_data(network_name, spiketimes_file, results_file):
    """Load pre-simulated network data"""
    # Load spiketimes data
    spiketimes = load_spiketimes_data(spiketimes_file)
    
    # Load results data
    results = load_results_data(results_file)

    print(f"Loading network data for {network_name}...")
        
    circuit_file = f"net_params/{network_name}/extracted_{network_name}_pathways_physiology.json"
    conn_stats_file = f"analysis_out/{network_name}/{network_name}_summary.json"
    populations_file = f"analysis_out/{network_name}/{network_name}_populations.csv"
        
    with open(circuit_file, 'r') as f:
        circuit_data = json.load(f)
    with open(conn_stats_file, 'r') as f:
        conn_stats = json.load(f)
        
    # Load population data to determine E/I counts
    N_E = 0  # excitatory neurons
    N_I = 0  # inhibitory neurons
    
    with open(populations_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            size = int(row['size'])
            if row['type'] == 'exc':
                N_E += size
            elif row['type'] == 'inh':
                N_I += size
    
    print(f"Using N_E={N_E}, N_I={N_I} for network {network_name}")
    # return  circuit_data, conn_stats, N_E, N_I
    # Convert spiketimes to the format expected by the analysis functions
    # First row is times, second row is neuron IDs
    times = spiketimes[0, :]
    senders = spiketimes[1, :]
    
    # Create event-like dictionaries for compatibility with existing code
    # For TC2CT network, E neurons are 1-N_E, I neurons are (N_E+1)-(N_E+N_I)
    espikes = {"times": times[senders <= N_E], 
               "senders": senders[senders <= N_E]}
    ispikes = {"times": times[senders > N_E], 
               "senders": senders[senders > N_E]}
    
    # Extract rates from results
    e_rate = results['e_rate']
    i_rate = results['i_rate']
    
    return espikes, ispikes, e_rate, i_rate, results



def load_spiketimes_data(filepath):
    """Load spiketimes data from pkl file"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

def load_results_data(filepath):
    """Load results data from pkl file"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data



def cut_warmup_time(spikes, warmup_time):
    # Removes initial warmup time from recorded spikes
    spikes["senders"] = spikes["senders"][spikes["times"] > warmup_time]
    spikes["times"] = spikes["times"][spikes["times"] > warmup_time]

    return spikes

def compute_rate(spikes, N_rec, sim_time):
    # Computes average rate from recorded spikes
    return 1.0 * len(spikes["times"]) / N_rec / sim_time * 1e3

def sort_spikes(spikes):
    # Sorts recorded spikes by node ID
    unique_node_ids = sorted(np.unique(spikes["senders"]))
    spiketrains = []
    for node_id in unique_node_ids:
        spiketrains.append(spikes["times"][spikes["senders"] == node_id])
    return unique_node_ids, spiketrains

def compute_cv(spiketrains):
    # Computes coefficient of variation from sorted spikes
    if spiketrains:
        isis = np.hstack([np.diff(st) for st in spiketrains])
        if len(isis) > 1:
            return np.std(isis) / np.mean(isis)
        else:
            return 0.0
    else:
        return 0.0

def bin_spiketrains(spiketrains, t_min, t_max, t_bin):
    # Bins sorted spikes
    bins = np.arange(t_min, t_max, t_bin)
    return bins, [np.histogram(s, bins=bins)[0] for s in spiketrains]

def compute_correlations(binned_spiketrains):
    # Computes correlations from binned spiketrains
    n = len(binned_spiketrains)
    if n > 1:
        cc = np.corrcoef(binned_spiketrains)
        return 1.0 / (n * (n - 1.0)) * (np.sum(cc) - n)
    else:
        return 0.0

def compute_statistics_with_rates(parameters, espikes, ispikes, e_rate=None, i_rate=None):
    espikes = cut_warmup_time(espikes, parameters["warmup_time"])
    ispikes = cut_warmup_time(ispikes, parameters["warmup_time"])

    erate = compute_rate(espikes, parameters["N_rec"], parameters["sim_time"])
    # use inhibitory spikes for inhibitory rate calculation
    irate = compute_rate(ispikes, parameters["N_rec"], parameters["sim_time"])

    enode_ids, espiketrains = sort_spikes(espikes)
    inode_ids, ispiketrains = sort_spikes(ispikes)

    ecv = compute_cv(espiketrains)
    icv = compute_cv(ispiketrains)

    ecorr = compute_correlations(bin_spiketrains(espiketrains, 0.0, parameters["sim_time"], 1.0)[1])
    icorr = compute_correlations(bin_spiketrains(ispiketrains, 0.0, parameters["sim_time"], 1.0)[1])

    return (np.mean(np.array([erate, irate])), np.mean(np.array([ecv, icv])), np.mean(np.array([ecorr, icorr])))

def simulate(parameters):
    def LambertWm1(x):
        # Using scipy to mimic the gsl_sf_lambert_Wm1 function.
        return sp.lambertw(x, k=-1 if x < 0 else 0).real

    def ComputePSPnorm(tauMem, CMem, tauSyn):
        a = tauMem / tauSyn
        b = 1.0 / tauSyn - 1.0 / tauMem

        # time of maximum
        t_max = 1.0 / b * (-LambertWm1(-np.exp(-1.0 / a) / a) - 1.0 / a)

        # maximum of PSP for current of unit amplitude
        return (
            np.exp(1.0)
            / (tauSyn * CMem * b)
            * ((np.exp(-t_max / tauMem) - np.exp(-t_max / tauSyn)) / b - t_max * np.exp(-t_max / tauSyn))
        )

    # number of excitatory neurons
    NE = int(parameters["gamma"] * parameters["N"])
    # number of inhibitory neurons
    NI = parameters["N"] - NE

    # number of excitatory synapses per neuron
    CE = int(parameters["epsilon"] * NE)
    # number of inhibitory synapses per neuron
    CI = int(parameters["epsilon"] * NI)

    tauSyn = 0.5  # synaptic time constant in ms
    tauMem = 20.0  # time constant of membrane potential in ms
    CMem = 250.0  # capacitance of membrane in in pF
    theta = 20.0  # membrane threshold potential in mV
    neuron_parameters = {
        "C_m": CMem,
        "tau_m": tauMem,
        "tau_syn_ex": tauSyn,
        "tau_syn_in": tauSyn,
        "t_ref": 2.0,
        "E_L": 0.0,
        "V_reset": 0.0,
        "V_m": 0.0,
        "V_th": theta,
    }
    J = 0.1  # postsynaptic amplitude in mV
    J_unit = ComputePSPnorm(tauMem, CMem, tauSyn)
    J_ex = J / J_unit  # amplitude of excitatory postsynaptic current
    # amplitude of inhibitory postsynaptic current
    J_in = -parameters["g"] * J_ex

    nu_th = (theta * CMem) / (J_ex * CE * np.exp(1) * tauMem * tauSyn)
    nu_ex = parameters["eta"] * nu_th
    p_rate = 1000.0 * nu_ex * CE
    # Ensure p_rate is non-negative to prevent NEST error
    p_rate = abs(p_rate)

    nest.ResetKernel()
    nest.set_verbosity("M_FATAL")

    nest.rng_seed = parameters["seed"]
    nest.resolution = parameters["dt"]

    nodes_ex = nest.Create("iaf_psc_alpha", NE, params=neuron_parameters)
    nodes_in = nest.Create("iaf_psc_alpha", NI, params=neuron_parameters)
    # create separate Poisson generators for excitatory and inhibitory
    # inputs so that each device's outgoing connections use the same
    # synapse type. Using a single device for both would raise
    # IllegalConnection in NEST (all outgoing connections from a device
    # must use the same synapse type).
    noise_ex = nest.Create("poisson_generator", params={"rate": p_rate})
    noise_in = nest.Create("poisson_generator", params={"rate": p_rate})
    espikes = nest.Create("spike_recorder", params={"label": "brunel-py-ex"})
    ispikes = nest.Create("spike_recorder", params={"label": "brunel-py-in"})

    nest.CopyModel("static_synapse", "excitatory", {"weight": J_ex, "delay": parameters["delay"]})
    nest.CopyModel("static_synapse", "inhibitory", {"weight": J_in, "delay": parameters["delay"]})

    nest.Connect(noise_ex, nodes_ex, syn_spec="excitatory")
    nest.Connect(noise_in, nodes_in, syn_spec="inhibitory")

    if parameters["N_rec"] > NE:
        raise ValueError(
            f'Requested recording from {parameters["N_rec"]} neurons, but only {NE} in excitatory population'
        )
    if parameters["N_rec"] > NI:
        raise ValueError(
            f'Requested recording from {parameters["N_rec"]} neurons, but only {NI} in inhibitory population'
        )
    nest.Connect(nodes_ex[: parameters["N_rec"]], espikes)
    nest.Connect(nodes_in[: parameters["N_rec"]], ispikes)

    conn_parameters_ex = {"rule": "fixed_indegree", "indegree": CE}
    nest.Connect(nodes_ex, nodes_ex + nodes_in, conn_parameters_ex, "excitatory")

    conn_parameters_in = {"rule": "fixed_indegree", "indegree": CI}
    nest.Connect(nodes_in, nodes_ex + nodes_in, conn_parameters_in, "inhibitory")

    nest.Simulate(parameters["sim_time"])

    return (espikes.events, ispikes.events)

def default_population_size(dimensions):
    # Returns a population size suited for the given number of dimensions
    # See Wierstra et al. (2014)
    return 4 + int(np.floor(3 * np.log(dimensions)))

def default_learning_rate_mu():
    # Returns a default learning rate for the mean of the search distribution
    # See Wierstra et al. (2014)
    return 1

def default_learning_rate_sigma(dimensions):
    # Returns a default learning rate for the standard deviation of the
    # search distribution for the given number of dimensions
    # See Wierstra et al. (2014)
    return (3 + np.log(dimensions)) / (12.0 * np.sqrt(dimensions))

def compute_utility(fitness):
    # Computes utility and order used for fitness shaping
    # See Wierstra et al. (2014)
    n = len(fitness)
    order = np.argsort(fitness)[::-1]
    fitness = fitness[order]
    utility = [np.max([0, np.log((n / 2) + 1)]) - np.log(k + 1) for k in range(n)]
    utility = utility / np.sum(utility) - 1.0 / n
    return order, utility


def optimize(
    func,
    mu,
    sigma,
    learning_rate_mu=None,
    learning_rate_sigma=None,
    population_size=None,
    fitness_shaping=True,
    mirrored_sampling=True,
    record_history=False,
    max_generations=2000,
    min_sigma=1e-8,
    verbosity=0,
    # is_active_fn=None,
    # silent_fitness=-1e6,
):
    ###########################################################################
    # Optimizes an objective function via evolution strategies using the
    # natural gradient of multinormal search distributions in natural
    # coordinates.  Does not consider covariances between parameters (
    # "Separable natural evolution strategies").
    # See Wierstra et al. (2014)
    #
    # Parameters
    # ----------
    # func: function
    #     The function to be maximized.
    # mu: float
    #     Initial mean of the search distribution.
    # sigma: float
    #     Initial standard deviation of the search distribution.
    # learning_rate_mu: float
    #     Learning rate of mu.
    # learning_rate_sigma: float
    #     Learning rate of sigma.
    # population_size: int
    #     Number of individuals sampled in each generation.
    # fitness_shaping: bool
    #     Whether to use fitness shaping, compensating for large
    #     deviations in fitness, see Wierstra et al. (2014).
    # mirrored_sampling: bool
    #     Whether to use mirrored sampling, i.e., evaluating a mirrored
    #     sample for each sample, see Wierstra et al. (2014).
    # record_history: bool
    #     Whether to record history of search distribution parameters,
    #     fitness values and individuals.
    # max_generations: int
    #     Maximal number of generations.
    # min_sigma: float
    #     Minimal value for standard deviation of search
    #     distribution. If any dimension has a value smaller than this,
    #     the search is stopped.
    # verbosity: bool
    #     Whether to continuously print progress information.
    #
    # Returns
    # -------
    # dict
    #     Dictionary of final parameters of search distribution and
    #     history.

    if not isinstance(mu, np.ndarray):
        raise TypeError("mu needs to be of type np.ndarray")
    if not isinstance(sigma, np.ndarray):
        raise TypeError("sigma needs to be of type np.ndarray")

    if learning_rate_mu is None:
        learning_rate_mu = default_learning_rate_mu()
    if learning_rate_sigma is None:
        learning_rate_sigma = default_learning_rate_sigma(mu.size)
    if population_size is None:
        population_size = default_population_size(mu.size)

    generation = 0
    mu_history = []
    sigma_history = []
    pop_history = []
    fitness_history = []

    while True:
        # create new population using the search distribution
        s = np.random.normal(0, 1, size=(population_size,) + np.shape(mu))
        z = mu + sigma * s

        # add mirrored perturbations if enabled
        if mirrored_sampling:
            z = np.vstack([z, mu - sigma * s])
            s = np.vstack([s, -s])

        # evaluate fitness for every individual in population
        fitness = np.fromiter((func(*zi) for zi in z), float)

        # print status if enabled
        if verbosity > 0:
            generation_info = {
                "generation": int(generation),
                "mean_fitness": float(np.mean(fitness)),
                "mu": [float(np.round(mu_i, 3)) for mu_i in mu],
                "sigma": [float(np.round(sigma_i, 3)) for sigma_i in sigma]
            }
            
            generation_info_str = (
                f"# Generation {generation:d} | fitness {np.mean(fitness):.3f} | "
                f'mu {", ".join(str(np.round(mu_i, 3)) for mu_i in mu)} | '
                f'sigma {", ".join(str(np.round(sigma_i, 3)) for sigma_i in sigma)}'
            )
            print(generation_info_str)
            
            # Save generation info to CSV file
            if network_name and optimization_output:
                csv_log_path = os.path.join(optimization_output, f"{network_name}")
                os.makedirs(csv_log_path, exist_ok=True)
                csv_log_path = os.path.join(csv_log_path, f"{network_name}_generation_log.csv")
                try:
                    # Check if file exists to determine if we need to write headers
                    file_exists = os.path.exists(csv_log_path)
                    
                    with open(csv_log_path, 'a', newline='') as csv_file:
                        writer = csv.writer(csv_file)
                        # Write header if file is new
                        if not file_exists:
                            writer.writerow(['generation', 'mean_fitness', 'mu_0', 'mu_1', 'sigma_0', 'sigma_1'])
                        
                        # Write data row
                        writer.writerow([
                            generation_info['generation'],
                            generation_info['mean_fitness'],
                            generation_info['mu'][0],
                            generation_info['mu'][1],
                            generation_info['sigma'][0],
                            generation_info['sigma'][1]
                        ])
                except Exception as e:
                    print(f"Warning: Could not save generation log to CSV: {e}")
        # apply fitness shaping if enabled
        if fitness_shaping:
            order, utility = compute_utility(fitness)
            s = s[order]
            z = z[order]
        else:
            utility = fitness

        # bookkeeping
        if record_history:
            mu_history.append(mu.copy())
            sigma_history.append(sigma.copy())
            pop_history.append(z.copy())
            fitness_history.append(fitness)

        # exit if max generations reached or search distributions are
        # very narrow
        if generation == max_generations or np.all(sigma < min_sigma):
            break

        # # stop before stepping into a completely silent regime
        # if np.all(fitness <= silent_fitness):
        #     if verbosity > 0:
        #         print(f"Stopping at generation {generation}: entire population is silent.")
        #     break

        # next_mu = mu + learning_rate_mu * sigma * np.dot(utility, s)
        # if is_active_fn is not None and not is_active_fn(next_mu):
        #     if verbosity > 0:
        #         print(
        #             f"Stopping at generation {generation} before becoming silent "
        #             f"(next_mu={np.round(next_mu, 3).tolist()}, keeping mu={np.round(mu, 3).tolist()})."
        #         )
        #     break

        # update parameter of search distribution via natural gradient
        # descent in natural coordinates
        # mu = next_mu
        mu += learning_rate_mu * sigma * np.dot(utility, s)
        sigma *= np.exp(learning_rate_sigma / 2.0 * np.dot(utility, s**2 - 1))

        generation += 1

    return {
        "mu": mu,
        "sigma": sigma,
        "fitness_history": np.array(fitness_history),
        "mu_history": np.array(mu_history),
        "sigma_history": np.array(sigma_history),
        "pop_history": np.array(pop_history),
    }


def optimize_network(optimization_parameters, simulation_parameters):
    # Searches for suitable network parameters to fulfill defined constraints

    np.random.seed(simulation_parameters["seed"])

    # SILENT_FITNESS = -1e6

    def objective_function(g, eta):
        # Returns the fitness of a specific network parametrization
        # if g <= 0 or eta <= 0:
        #     return SILENT_FITNESS

        # create local copy of parameters that uses parameters given
        # by optimization algorithm
        simulation_parameters_local = simulation_parameters.copy()
        simulation_parameters_local["g"] = g
        simulation_parameters_local["eta"] = eta

        # Check if eta is negative and handle appropriately
        if eta < 0:
            # Return a very bad fitness score for negative eta values
            return -np.inf
        
        # perform the network simulation
        espikes, ispikes = simulate(simulation_parameters_local)
        # if len(espikes["times"]) == 0 or len(ispikes["times"]) == 0:
        #     return SILENT_FITNESS

        # analyse the result and compute fitness
        rate, cv, corr = compute_statistics_with_rates(simulation_parameters, espikes, ispikes)
        # if rate <= 0.0 or not np.all(np.isfinite([rate, cv, corr])):
        #     return SILENT_FITNESS

        fitness = (
            -optimization_parameters["fitness_weight_rate"] * (rate - optimization_parameters["target_rate"]) ** 2
            - optimization_parameters["fitness_weight_cv"] * (cv - optimization_parameters["target_cv"]) ** 2
            - optimization_parameters["fitness_weight_corr"] * (corr - optimization_parameters["target_corr"]) ** 2
        )

        return fitness

    # def is_active_mu(candidate_mu):
    #     g, eta = float(candidate_mu[0]), float(candidate_mu[1])
    #     if g <= 0 or eta <= 0:
    #         return False
    #     simulation_parameters_local = simulation_parameters.copy()
    #     simulation_parameters_local["g"] = g
    #     simulation_parameters_local["eta"] = eta
    #     espikes, ispikes = simulate(simulation_parameters_local)
    #     if len(espikes["times"]) == 0 or len(ispikes["times"]) == 0:
    #         return False
    #     rate, cv, corr = compute_statistics_with_rates(simulation_parameters, espikes, ispikes)
    #     return rate > 0.0 and bool(np.all(np.isfinite([rate, cv, corr])))

    return optimize(
        objective_function,
        np.array(optimization_parameters["mu"], dtype=float),
        np.array(optimization_parameters["sigma"], dtype=float),
        max_generations=optimization_parameters["max_generations"],
        record_history=True,
        verbosity=optimization_parameters["verbosity"],
        # is_active_fn=is_active_mu,
        # silent_fitness=SILENT_FITNESS,
    )


if __name__ == "__main__":
    optimization_output = "nest_optimization_results"
    if not os.path.exists(optimization_output):
        os.makedirs(optimization_output, exist_ok=True)
        print(f"Created directory: {optimization_output}")

    _net_files_dir = Path(__file__).resolve().parent.parent / "net_files"
    network_names = sorted(
        p.name.removesuffix(".net.nml") for p in _net_files_dir.glob("*.net.nml")
    )
    for network_name, spiketimes_file, results_file in available_network_data("yaml_nest/pkl_files"):
        espikes, ispikes, e_rate, i_rate, results = load_and_process_network_data(
            network_name, spiketimes_file, results_file
        )
        print(f"Loaded pre-simulated data for {network_name}")
        print(f"E-rate: {e_rate}, I-rate: {i_rate}")
           
        # Calculate total neurons and gamma based on actual data
        # Try to get N_E and N_I from results with proper fallback
        if 'network_params' in results:
            network_params = results['network_params']
            if 'net_dict' in network_params and 'N_E' in network_params['net_dict']:
                N_E = network_params['net_dict']['N_E']
                N_I = network_params['net_dict']['N_I']
            elif 'N' in network_params and isinstance(network_params['N'], (list, tuple)) and len(network_params['N']) >= 2:
                N_E = network_params['N'][0]
                N_I = network_params['N'][1]

        N_total = e_rate + i_rate
        gamma = e_rate / N_total if N_total > 0 else 0.8  # fallback to default if no neurons
        
        # Scale down network to prevent exceeding NEST connection limits
        # Maximum recommended total neurons to avoid connection limit issues
        MAX_NEURONS = 5000  
        scale_factor = min(1.0, MAX_NEURONS / N_total) if N_total > 0 else 1.0
        
        # Apply scaling to get manageable network sizes
        scaled_N_E = max(1, int(e_rate * scale_factor))  # Ensure at least 1 neuron
        scaled_N_I = max(1, int(i_rate * scale_factor))  # Ensure at least 1 neuron
        # scaled_N_E = max(1, int(N_E * scale_factor))  # Ensure at least 1 neuron
        # scaled_N_I = max(1, int(N_I * scale_factor))  # Ensure at least 1 neuron
        scaled_N_total = scaled_N_E + scaled_N_I
        
        # Recalculate gamma based on scaled values to maintain proportion
        scaled_gamma = scaled_N_E / scaled_N_total
        
        # Adjust N_rec to be reasonable for the network size
        N_rec = min(100, scaled_N_E, scaled_N_I) if scaled_N_E > 0 and scaled_N_I > 0 else 10
        N_rec = max(1, N_rec)  # Ensure at least 1 neuron is recorded
        
        simulation_parameters = {
            "seed": 123,
            "dt": 0.1,  # (ms) simulation resolution
            "sim_time": 1000.0,  # (ms) simulation duration
            "warmup_time": 300.0,  # (ms) duration ignored during analysis
            "delay": 1.5,  # (ms) synaptic delay
            "g": None,  # relative ratio of excitation and inhibition
            "eta": None,  # relative strength of external drive
            "epsilon": 0.1,  # average connectivity of network
            "N": scaled_N_total,  # number of neurons in network based on scaled data
            "gamma": scaled_gamma,  # relative size of excitatory and inhibitory population
            "N_rec": N_rec,  # number of neurons to record activity from
        }

        optimization_parameters = {
            "verbosity": 1,  # print progress over generations
            "max_generations": 20,  # maximal number of generations
            "target_rate": 1.89,  # (spikes/s) target rate
            "target_corr": 0.0,  # target correlation
            "target_cv": 1.0,  # target coefficient of variation
            "mu": [1.0, 3.0],  # initial mean for search distribution # (mu(g), mu(eta))
            "sigma": [0.15, 0.05],  # initial sigma for search  # distribution (sigma(g), sigma(eta))
            # hyperparameters of the fitness function; these are used to
            # compensate for the different typical scales of the
            # individual measures, rate ~ O(1), cv ~ (0.1), corr ~ O(0.01)
            "fitness_weight_rate": 1.0,  # relative weight of rate deviation
            "fitness_weight_cv": 10.0,  # relative weight of cv deviation
            "fitness_weight_corr": 100.0,  # relative weight of corr deviation
        }

        # optimize network parameters
        optimization_result = optimize_network(optimization_parameters, simulation_parameters)

        simulation_parameters["g"] = optimization_result["mu"][0]
        simulation_parameters["eta"] = optimization_result["mu"][1]

        espikes, ispikes = simulate(simulation_parameters)

        rate, cv, corr = compute_statistics_with_rates(simulation_parameters, espikes, ispikes)
        statistics_info = {
            "rate": float(rate),
            "cv": float(cv),
            "correlation": float(corr)
        }
        
        statistics_info_str = "Statistics after optimization: Rate: {:.3f}, cv: {:.3f}, correlation: {:.3f}".format(rate, cv, corr)
        print(statistics_info_str)

        # Save statistics info to YAML file
        if network_name and optimization_output:
            try:
                import yaml
                yaml_available = True
            except ImportError:
                yaml_available = False
                
            if yaml_available:
                yaml_stats_path = os.path.join(optimization_output, f"{network_name}/{network_name}_final_statistics.yaml")
                os.makedirs(os.path.dirname(yaml_stats_path), exist_ok=True)
                try:
                    with open(yaml_stats_path, 'w') as yaml_file:
                        yaml.safe_dump(statistics_info, yaml_file, default_flow_style=False)
                except Exception as e:
                    print(f"Warning: Could not save statistics to YAML: {e}")
            
        # plot results
        fig = plt.figure(figsize=(18, 5))  # Increased figure width from 15 to 18 and height from 4 to 5
        # Use subplot2grid for more flexible layout control
        ax1 = plt.subplot2grid((1, 3), (0, 0), fig=fig)  # First column
        ax2 = plt.subplot2grid((1, 3), (0, 1), fig=fig)  # Second column
        ax3 = plt.subplot2grid((1, 3), (0, 2), projection='3d', fig=fig)  # Third column with 3D projection

        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Neuron id")

        ax2.set_xlabel(r"Relative strength of inhibition $g$")
        ax2.set_ylabel(r"Relative strength of external drive $\eta$")

        ax3.set_xlabel("Generation")
        ax3.set_ylabel("Individual")
        ax3.set_zlabel("Fitness")

        # raster plot
        # Group spike times by neuron ID for eventplot
        unique_senders = np.unique(espikes["senders"])
        spike_trains = [espikes["times"][espikes["senders"] == sender] for sender in unique_senders]
        
        # Only plot if we have spike data
        if len(spike_trains) > 0 and len(unique_senders) > 0:
            # Create a color map for different neurons
            colors = plt.get_cmap('coolwarm')(np.linspace(0, 1, len(unique_senders))).tolist()
            ax1.eventplot(spike_trains, lineoffsets=unique_senders.tolist(), 
                          linelengths=1, colors=colors, alpha=0.7)
        else:
            # Plot a simple message if no spikes
            ax1.text(0.5, 0.5, 'No spike data available', transform=ax1.transAxes, 
                     ha='center', va='center', fontsize=12)

        # search distributions and individuals
        for mu, sigma in zip(optimization_result["mu_history"], optimization_result["sigma_history"]):
            # Draw ellipse representing sigma (standard deviation) - scaled down by 5 times
            ellipse = Ellipse(xy=mu, width=0.4 * sigma[0], height=0.4 * sigma[1], 
                              alpha=0.3, facecolor='lightblue', edgecolor='blue', 
                              linewidth=1)
            ellipse.set_clip_box(ax2.bbox)
            ax2.add_artist(ellipse)
            
            # Define royal blue color
            royal_blue = [0.25, 0.41, 0.88]  # RGB values for royal blue
            # Create highlighted circle at mu position, placed in background to avoid covering scatters
            c = Circle((mu[0], mu[1]), radius=0.03, clip_on=False, zorder=10, linewidth=2.5,
                       edgecolor=royal_blue + [0.3], facecolor='none',
                       path_effects=[withStroke(linewidth=7)])
            ax2.add_artist(c)
        ax2.plot(
            optimization_result["mu_history"][:, 0],
            optimization_result["mu_history"][:, 1],
            marker=".",
            color="k",
            alpha=0.5,
        )
        for generation in optimization_result["pop_history"]:
            ax2.scatter(generation[:, 0], generation[:, 1], marker='*')

        # fitness over generations in 3D
        generations = np.arange(len(optimization_result["fitness_history"]))
        fitness_history = optimization_result["fitness_history"]
        
        # Create a colorful colormap for the visualization
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(generations)))
        
        # Plot fitness evolution in 3D with proper axis assignments
        # X-axis: Generation
        # Y-axis: Individual
        # Z-axis: Fitness value
        
        # Store all individuals and their positions for better visualization
        all_individual_positions = []
        
        # Plot each individual's fitness across generations
        for gen_idx, (generation_fitness, color) in enumerate(zip(fitness_history, colors)):
            # Filter out NaN values
            finite_mask = np.isfinite(generation_fitness)
            if not np.any(finite_mask):
                all_individual_positions.append(np.array([]))  # Empty array for this generation
                continue  # Skip if no finite values
                
            finite_fitness = generation_fitness[finite_mask]
            n_individuals = len(finite_fitness)
            # Center individuals around 0 on Y-axis for better visualization
            individuals = np.arange(n_individuals) - n_individuals / 2
            
            # Store positions for this generation
            all_individual_positions.append(individuals)
            
            # Plot this generation's individuals
            ax3.scatter(
                np.full(n_individuals, gen_idx),  # X: current generation
                individuals,                      # Y: individual index (centered)
                finite_fitness,                   # Z: fitness value (filtered)
                color=color, 
                alpha=0.7,
                depthshade=True
            )
            
            # Connect individuals across generations if not the first generation
            if gen_idx > 0:
                prev_generation_fitness = fitness_history[gen_idx - 1]
                prev_finite_mask = np.isfinite(prev_generation_fitness)
                if np.any(prev_finite_mask):  # Only if previous generation has finite values
                    prev_finite_fitness = prev_generation_fitness[prev_finite_mask]
                    # Create lines between current and previous generation
                    # For simplicity, connect each individual to the average position of previous generation
                    mean_prev_fitness = np.mean(prev_finite_fitness)
                    mean_curr_fitness = np.mean(finite_fitness)
                    prev_individuals = all_individual_positions[gen_idx-1]
                    mean_prev_individuals = np.mean(prev_individuals) if len(prev_individuals) > 0 else 0
                    mean_curr_individuals = np.mean(individuals) if len(individuals) > 0 else 0
                    ax3.plot(
                        [gen_idx-1, gen_idx],
                        [mean_prev_individuals, mean_curr_individuals],  # Centered Y positions
                        [mean_prev_fitness, mean_curr_fitness],
                        color='gray',
                        alpha=0.3,
                        linewidth=0.5
                    )
        
        # Plot mean fitness across generations (only using finite values)
        finite_means = []
        finite_stds = []
        finite_generations = []
        
        for gen_idx, generation_fitness in enumerate(fitness_history):
            finite_mask = np.isfinite(generation_fitness)
            if np.any(finite_mask):  # Only process if there are finite values
                finite_fitness = generation_fitness[finite_mask]
                finite_means.append(np.mean(finite_fitness))
                finite_stds.append(np.std(finite_fitness))
                finite_generations.append(gen_idx)
        
        # Plot mean fitness across generations (only using finite values)
        # Do this after setting axis limits so the plot is correctly positioned
        if len(finite_means) > 0:
            # Convert to numpy arrays for plotting
            finite_means = np.array(finite_means)
            finite_stds = np.array(finite_stds)
            finite_generations = np.array(finite_generations)
            
            # Mean fitness trajectory - place it at y=0 for visibility
            ax3.plot(
                finite_generations, 
                np.zeros_like(finite_generations),  # Keep at y=0 for clear visibility
                finite_means, 
                color='green', 
                linewidth=2, 
                alpha=0.8,
                label='Mean Fitness'
            )
            
            # Add error bars for standard deviation
            for gen, mean, std in zip(finite_generations, finite_means, finite_stds):
                ax3.plot(
                    [gen, gen], 
                    [0, 0], 
                    [mean - std, mean + std], 
                    color='green', 
                    alpha=0.5, 
                    linewidth=1
                )
        
        # Set appropriate axis limits and labels
        if len(generations) > 0:
            ax3.set_xlim(-0.5, len(generations) - 0.5)
            
            # Y-axis: individual indices
            if len(all_individual_positions) > 0:
                max_individuals = max(len(pos) for pos in all_individual_positions if len(pos) > 0)
                # Center Y axis around 0
                y_range = max_individuals / 2 if max_individuals > 0 else 0.5
                ax3.set_ylim(-y_range - 0.5, y_range + 0.5)
            else:
                ax3.set_ylim(-0.5, 0.5)
            
            # Z-axis: fitness values
            all_fitness = np.concatenate(fitness_history) if len(fitness_history) > 0 else np.array([])
            finite_all_fitness = all_fitness[np.isfinite(all_fitness)] if len(all_fitness) > 0 else np.array([])
            
            if len(finite_all_fitness) > 0:
                z_min, z_max = np.min(finite_all_fitness), np.max(finite_all_fitness)
                z_range = z_max - z_min if z_max != z_min else 1
                z_range = max(z_range, 1e-6)
                ax3.set_zlim(z_min - 0.1 * z_range, z_max + 0.1 * z_range)
            else:
                ax3.set_zlim(-1, 1)
        # Save figure to the dedicated simulation results directory
        output_dir = os.path.join(optimization_output, f"{network_name}")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{network_name}_evolution_strategies.png")
        fig.savefig(output_path)
        print(f"Saved figure to: {output_path}")
        plt.close(fig)  # Close the figure to free memory
