#!/usr/bin/env python3
"""
Generate network params using physiology values weighted by per-population connectivity.
This script matches pathway keys from `net_params/*pathways_physiology.json` to
components in `analysis_out/{network}_summary.json`'s `per_population_table` by
matching the suffix after ':' (e.g., 'L23_PC') to component names and uses
'elec_in' (or 'inputs') as weights.

Writes YAMLs into `yaml/`.
"""
import os, glob, json, statistics
from pathlib import Path
from copy import deepcopy

try:
    import yaml
except Exception:
    raise RuntimeError('PyYAML required: pip install pyyaml')

# Network IDs extracted from net_files/*.net.nml
_net_files_dir = Path(__file__).resolve().parent.parent / "net_files"
network_ids = sorted(
    p.name.removesuffix(".net.nml") for p in _net_files_dir.glob("*.net.nml")
)


def weighted_median(values, weights):
    if not values:
        return None
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = sum(weights)
    if total <= 0:
        return None
    cum = 0.0
    for v,w in pairs:
        cum += w
        if cum >= total/2.0:
            return v
    return pairs[-1][0]


def load_template():
    cands = glob.glob('*_network_params.yaml')
    pref = [c for c in cands if 'optimus' in c or 'max' in c]
    pick = pref[0] if pref else (cands[0] if cands else None)
    if pick:
        with open(pick,'r') as fh:
            return yaml.safe_load(fh)
    # minimal
    return {
        'network_id': 'TEMPLATE', 'populations': ['E','I'], 'N':[100,100],
        'p':0.001,
        'g':5.0,
        'connection_rule':'fixed_indegree',
        'neuron_type':'iaf_psc_delta','multapses':False,
        'C':{'val':1.0,'unit':'pF'}, 'tau_m':{'val':20.0,'unit':'ms'},
        'tau_r':{'val':2.0,'unit':'ms'}, 'V_0_rel':{'val':0.0,'unit':'mV'},
        'V_th_rel':{'val':15.0,'unit':'mV'}, 'E_L':{'val':0.0,'unit':'mV'},
        'V_m':{'val':0.0,'unit':'mV'}, 'tau_s':{'val':0.0,'unit':'ms'},
        'd':{'val':1.0,'unit':'ms'}, 'delay_dist':'none',
        'j':{'val':0.8,'unit':'mV'}, 
        'gaussianize':True, 'j_std':0.2,
        'nu_ext':{'val':[1017.73,220.58],'unit':'Hz'}, 
        'I_ext':{'val':1.0,'unit':'pA'}
    }


def compute_p_from_anatomy(anatomy_file):
    """
    Compute average connection probability from anatomy file
    """
    if not os.path.exists(anatomy_file):
        return None
        
    try:
        with open(anatomy_file, 'r') as fh:
            anatomy_data = json.load(fh)
        
        # Extract all connection probabilities
        connection_probs = []
        for connection_key, connection_data in anatomy_data.items():
            if isinstance(connection_data, dict) and 'connection_probability' in connection_data:
                try:
                    prob = float(connection_data['connection_probability'])
                    connection_probs.append(prob)
                except (ValueError, TypeError):
                    continue
        
        # Return average if we have any probabilities
        if connection_probs:
            avg_prob = sum(connection_probs) / len(connection_probs)
            return max(min(avg_prob, 1.0), 1e-8)  # Clamp between 1e-8 and 1.0
        
        return None
    except Exception as e:
        print(f'  could not read anatomy file {anatomy_file}: {e}')
        return None


def compute_g_from_summary(anatomy_file):
    """
    Compute g (ratio based on correlation) from analysis connection stats file
    using g = abs(1/correlation)
    """
    # Convert anatomy file path to connection stats file path
    if not os.path.exists(anatomy_file):
        return None
    
    # Derive connection stats file path from anatomy file path
    network_name = os.path.basename(anatomy_file).replace('extracted_', '').replace('_anatomy.json', '')
    primary_stats_file = os.path.join('analysis_out', network_name, f'{network_name}_connection_stats.json')
    fallback_stats_file = os.path.join('analysis_out', f'{network_name}_connection_stats.json')
    connection_stats_file = primary_stats_file if os.path.exists(primary_stats_file) else fallback_stats_file
    
    if not os.path.exists(connection_stats_file):
        return None
        
    try:
        with open(connection_stats_file, 'r') as fh:
            connection_stats_data = json.load(fh)
        
        # Extract correlation value
        correlation = connection_stats_data.get('correlation')
        
        if correlation is not None and correlation != 0:
            # Calculate g as absolute value of reciprocal of correlation
            g_value = abs(1.0 / correlation)
            return max(min(g_value, 10.0), 0.1)  # Clamp between 0.1 and 10.0
        
        return None
    except Exception as e:
        print(f'  could not read connection stats file {connection_stats_file}: {e}')
        return None


def compute_nu_ext_from_anatomy(anatomy_file, exc, inh):
    """
    Compute external input rates based on anatomy data and network size.
    Based on biological data where neurons receive inputs from a large pool of 
    neurons outside the local circuit.
    """
    if not os.path.exists(anatomy_file):
        return None
    
    try:
        with open(anatomy_file, 'r') as fh:
            anatomy_data = json.load(fh)
        
        # Count the number of different connection types to estimate external inputs
        exc_connections = 0
        inh_connections = 0
        
        # Look for connections that might indicate external inputs
        # These would typically be connections with high connection probability
        # or connections that don't follow the typical patterns within the network
        for connection_key, connection_data in anatomy_data.items():
            if isinstance(connection_data, dict) and 'connection_probability' in connection_data:
                try:
                    prob = float(connection_data['connection_probability'])
                    # Connections with very high probability might be external inputs
                    # Or connections with specific naming patterns
                    if prob > 0.5:  # Threshold for "external-like" connections
                        # Try to determine if this is an excitatory or inhibitory connection
                        # based on the naming convention
                        if any(x in connection_key.lower() for x in ['exc', 'ex']):
                            exc_connections += 1
                        elif any(x in connection_key.lower() for x in ['inh', 'in']):
                            inh_connections += 1
                        else:
                            # Default to excitatory for high probability connections
                            exc_connections += 1
                except (ValueError, TypeError):
                    continue
        
        # Estimate external rates based on the number of external connections
        # and typical biological values
        # For cortical networks, typical external rates are in the range of 10-1000 Hz
        # with E typically higher than I
        
        # Scaling factor based on network size - larger networks need lower external rates
        # to maintain similar dynamics
        scaling_factor = max(1.0, 10000.0 / max(exc + inh, 1))
        
        # Baseline rates based on biological data
        baseline_exc_rate = 500.0  # Hz
        baseline_inh_rate = 100.0  # Hz
        
        # Adjust rates based on detected external connections
        if exc_connections > 0 or inh_connections > 0:
            nu_ext_E = baseline_exc_rate * (1 + exc_connections * 0.1) * scaling_factor
            nu_ext_I = baseline_inh_rate * (1 + inh_connections * 0.1) * scaling_factor
        else:
            # Default values if no clear external connections detected
            nu_ext_E = baseline_exc_rate * scaling_factor
            nu_ext_I = baseline_inh_rate * scaling_factor
        
        # Ensure rates are within reasonable bounds
        nu_ext_E = max(10.0, min(nu_ext_E, 2000.0))
        nu_ext_I = max(5.0, min(nu_ext_I, 500.0))
        
        return [nu_ext_E, nu_ext_I]
        
    except Exception as e:
        print(f'  could not compute nu_ext from anatomy file {anatomy_file}: {e}')
        return None


def compute_j_from_physiology(physio_files, comp_weights):
    """
    Compute postsynaptic amplitude j based on physiology data weighted by per-population connectivity.
    This function reads the physiology files and computes a weighted median of epsp_mean values.
    """
    # collect pathway values and per-pathway aggregated weight
    pathway_vals = []
    pathway_weights = []

    for pf in physio_files:
        try:
            with open(pf,'r') as fh:
                phys = json.load(fh)
        except Exception as e:
            print('  could not read', pf, e)
            continue
        for path_key, info in phys.items():
            if not isinstance(info, dict):
                continue
            # get epsp_mean
            epsp = info.get('epsp_mean')
            if epsp is None:
                continue
            # compute weight by matching suffix of path_key to components
            suffix = path_key.split(':')[-1]
            wsum = 0
            for comp, w in comp_weights.items():
                if suffix in comp:
                    try:
                        wsum += float(w)
                    except Exception:
                        pass
            if wsum <= 0:
                # fallback to non-zero uniform weight 1
                wsum = 1.0
            try:
                pathway_vals.append(float(epsp))
                pathway_weights.append(wsum)
            except Exception:
                pass

    # compute weighted median
    j_val = weighted_median(pathway_vals, pathway_weights) if pathway_vals else None
    return j_val


def compute_j_std_from_physiology(physio_files, comp_weights):
    """
    Compute postsynaptic amplitude standard deviation j_std based on physiology data 
    weighted by per-population connectivity.
    This function reads the physiology files and computes a weighted median of epsp_std values.
    """
    # collect pathway values and per-pathway aggregated weight
    pathway_vals = []
    pathway_weights = []

    for pf in physio_files:
        try:
            with open(pf,'r') as fh:
                phys = json.load(fh)
        except Exception as e:
            print('  could not read', pf, e)
            continue
        for path_key, info in phys.items():
            if not isinstance(info, dict):
                continue
            # get epsp_std
            epsp_std = info.get('epsp_std')
            if epsp_std is None:
                continue
            # compute weight by matching suffix of path_key to components
            suffix = path_key.split(':')[-1]
            wsum = 0
            for comp, w in comp_weights.items():
                if suffix in comp:
                    try:
                        wsum += float(w)
                    except Exception:
                        pass
            if wsum <= 0:
                # fallback to non-zero uniform weight 1
                wsum = 1.0
            try:
                pathway_vals.append(float(epsp_std))
                pathway_weights.append(wsum)
            except Exception:
                pass

    # compute weighted median
    j_std_val = weighted_median(pathway_vals, pathway_weights) if pathway_vals else None
    return j_std_val


def compute_d_from_physiology(physio_files, comp_weights):
    """
    Compute delay d based on physiology data weighted by per-population connectivity.
    This function reads the physiology files and computes a weighted median of latency_mean values.
    Since there's no direct 'delay' field, we use 'latency_mean' as a proxy for synaptic delay.
    """
    # collect pathway values and per-pathway aggregated weight
    pathway_vals = []
    pathway_weights = []

    for pf in physio_files:
        try:
            with open(pf,'r') as fh:
                phys = json.load(fh)
        except Exception as e:
            print('  could not read', pf, e)
            continue
        for path_key, info in phys.items():
            if not isinstance(info, dict):
                continue
            # get latency_mean as a proxy for delay
            latency_mean = info.get('latency_mean')
            if latency_mean is None:
                continue
            # compute weight by matching suffix of path_key to components
            suffix = path_key.split(':')[-1]
            wsum = 0
            for comp, w in comp_weights.items():
                if suffix in comp:
                    try:
                        wsum += float(w)
                    except Exception:
                        pass
            if wsum <= 0:
                # fallback to non-zero uniform weight 1
                wsum = 1.0
            try:
                pathway_vals.append(float(latency_mean))
                pathway_weights.append(wsum)
            except Exception:
                pass

    # compute weighted median
    d_val = weighted_median(pathway_vals, pathway_weights) if pathway_vals else None
    return d_val


os.makedirs('yaml', exist_ok=True)
template = load_template()

for nid in network_ids:
    print('Processing', nid)
    summary_f = os.path.join('analysis_out', nid, f'{nid}_summary.json')
    if not os.path.exists(summary_f):
        summary_f = os.path.join('analysis_out', f'{nid}_summary.json')

    physio_files = glob.glob(os.path.join('net_params', nid, f'extracted_{nid}_*pathways_physiology.json'))
    if not physio_files:
        physio_files = glob.glob(os.path.join('net_params', f'extracted_{nid}_*pathways_physiology.json'))

    anatomy_file = os.path.join('net_params', nid, f'extracted_{nid}_anatomy.json')
    if not os.path.exists(anatomy_file):
        anatomy_file = os.path.join('net_params', f'extracted_{nid}_anatomy.json')
    
    # fallback to any extracted_{nid}_*.json
    if not physio_files:
        physio_files = (
            glob.glob(os.path.join('net_params', nid, f'extracted_{nid}_*.json'))
            or glob.glob(os.path.join('net_params', f'extracted_{nid}_*.json'))
        )

    if not os.path.exists(summary_f):
        print('missing summary, skipping')
        continue
    with open(summary_f,'r') as fh:
        summary = json.load(fh)

    cell_counts = summary.get('cell_counts',{})
    exc = int(cell_counts.get('exc_cells', cell_counts.get('exc',0) or 0))
    inh = int(cell_counts.get('inh_cells', cell_counts.get('inh',0) or 0))
    
    # Compute p from anatomy file instead of synaptic contacts
    p_est = compute_p_from_anatomy(anatomy_file)
    if p_est is None:
        # Fallback to original method if anatomy file is not available
        syn = summary.get('synaptic_contacts',{})
        total_syn = int(syn.get('total_syn_contacts') or syn.get('total',0) or 0)
        p_est = compute_p_estimate(total_syn, exc, inh)

    perpop = summary.get('per_population_table',{})
    # build list of component names and their available weights
    comp_weights = {}
    for comp, v in perpop.items():
        # prefer elec_in, fallback to inputs or total_in
        w = v.get('elec_in') or v.get('inputs') or v.get('total_in') or 0
        comp_weights[comp] = w

    # Compute j from physiology data using weighted median
    j_val = compute_j_from_physiology(physio_files, comp_weights)
    
    # Compute j_std from physiology data using weighted median of epsp_std
    j_std_val = compute_j_std_from_physiology(physio_files, comp_weights)
    
    # Compute d from physiology data using weighted median of latency_mean
    d_val = compute_d_from_physiology(physio_files, comp_weights)

    conf = deepcopy(template)
    conf['network_id'] = nid
    conf['N'] = [exc, inh]
    conf['p'] = p_est
    
    # Compute g from summary file
    g_est = compute_g_from_summary(anatomy_file)
    if g_est is not None:
        conf['g'] = g_est
    
    if j_val is not None:
        conf['j'] = {'val': float('{:.6g}'.format(j_val)), 'unit': 'mV'}
    if j_std_val is not None:
        conf['j_std'] = float('{:.6g}'.format(j_std_val))
    if d_val is not None:
        conf['d'] = {'val': float('{:.6g}'.format(d_val)), 'unit': 'ms'}

    # Compute nu_ext based on anatomy data
    nu_ext_vals = compute_nu_ext_from_anatomy(anatomy_file, exc, inh)
    if nu_ext_vals is not None:
        conf['nu_ext'] = {'val': nu_ext_vals, 'unit': 'Hz'}
    else:
        # Fallback to heuristic if anatomy-based computation fails
        Ntot = exc + inh
        if Ntot < 2000:
            conf['nu_ext'] = {'val':[610.12,71.03], 'unit':'Hz'}
        elif Ntot < 50000:
            conf['nu_ext'] = {'val':[460.0,45.0], 'unit':'Hz'}
        else:
            conf['nu_ext'] = {'val':[425.0,40.0], 'unit':'Hz'}

    # Remove p_refined and p_refined_val if they exist in the template
    if 'p_refined' in conf:
        del conf['p_refined']
    if 'p_refined_val' in conf:
        del conf['p_refined_val']

    outp = os.path.join('yaml', f'{nid}_network_params.yaml')
    with open(outp,'w') as fh:
        yaml.safe_dump(conf, fh, sort_keys=False)
    print(f'  wrote {outp} N={exc}+{inh} p={conf["p"]} j={conf.get("j")} j_std={conf.get("j_std")}')