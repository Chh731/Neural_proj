import os
import numpy as np
import logging
import time
from graph_tool.all import *
import graph_tool.all as gt
from pyneuroml.pynml import read_neuroml2_file
from utils import (get_pop_type, get_Vprefix, get_Region, get_layer, get_input_type, get_gen_type)

logger = logging.getLogger(__name__)

def merge_graph(nml_doc,
                V_intra=0.5, V_inter=0.5,
                R_intra=0.5, R_inter=0.5,
                L_intra=0.5, L_inter=0.5):
    """
    Build G1 (populations + projections), G2 (inputs + input lists),
    merge into union graph U, compute layout and blockmodels.

    Parameters
    ----------
    nml_doc : NeuroMLDocument
        Parsed NeuroML2 document
    V_intra, V_inter, R_intra, R_inter, L_intra, L_inter : float
        Connection filtering probabilities

    Returns
    -------
    dict
        Dictionary containing:
        - U, pos, label
        - G1, G2
        - Property maps: vprop_name, vprop_type, vprop_size (G1),
          vp_name, vp_type, vp_size (G2),
          edge_weight (U/merged context), etc.
        - Blockmodel states: state_ndc, state_dc
        - Block maps: ndc_b, dc_b
    """
    # ---------------- Step 1: G1 (populations) ----------------
    N1 = len(nml_doc.networks[0].populations)
    G1 = gt.price_network(N1, directed=True)

    vprop_name = G1.new_vp("string")
    vprop_type = G1.new_vp("string")
    vprop_size = G1.new_vp("double")

    pop_map = {}
    pop_type_stats = {}
    pop_states = {}
    for pop in nml_doc.networks[0].populations:
        v1 = G1.add_vertex()
        vprop_name[v1] = pop.id
        vertex_type = get_Vprefix(pop.id)
        pop_type = get_pop_type(pop.id)
        vprop_type[v1] = pop_type
        size = float(pop.size) if hasattr(pop, 'size') else 1.0
        vprop_size[v1] = np.log1p(size) * 2
        pop_map[pop.id] = v1
        pop_states[vertex_type] = pop_states.get(vertex_type, 0) + 1
        pop_type_stats[pop_type] = pop_type_stats.get(pop_type, 0) + 1

    logging.info(f"Detected {len(pop_map)} pop vertices: {pop_type_stats}")
    logging.info(f"pop_states: {pop_states}")

    eprop_type = G1.new_ep("string")
    eprop_width = G1.new_ep("double")
    eprop_color = G1.new_ep("vector<double>")
    edge_weight_g1 = G1.new_ep("double")
    edge_type_g1 = G1.new_ep("string")
    edge_count = {'continuous': 0, 'electrical': 0}

    # Continuous projections
    for Syn_proj in nml_doc.networks[0].continuous_projections:
        pre = Syn_proj.presynaptic_population
        post = Syn_proj.postsynaptic_population
        if (pre in pop_map and post in pop_map and
                hasattr(Syn_proj, 'continuous_connection_instance_ws') and
                len(Syn_proj.continuous_connection_instance_ws) > 0):

            Vprefix_pre = get_Vprefix(pre)
            Vprefix_post = get_Vprefix(post)
            Vprob = V_intra if Vprefix_pre == Vprefix_post else V_inter
            v_pass = (np.random.rand() < Vprob)

            Region_pre = get_Region(pre)
            Region_post = get_Region(post)
            Rprob = R_intra if Region_pre == Region_post else R_inter
            r_pass = (np.random.rand() < Rprob)

            layer_pre = get_layer(pre)
            layer_post = get_layer(post)
            Lprob = L_intra if layer_pre == layer_post else L_inter
            l_pass = (np.random.rand() < Lprob)

            inter_module = (Vprefix_pre != Vprefix_post) or (Region_pre != Region_post) or (layer_pre != layer_post)
            if inter_module:
                if (r_pass and v_pass and l_pass and np.random.rand() < 0.5):
                    Syn_w = Syn_proj.continuous_connection_instance_ws[0].weight
                    e1 = G1.add_edge(pop_map[pre], pop_map[post])
                    if r_pass and v_pass:
                        eprop_width[e1] = 0.2
                        eprop_color[e1] = [0.0, 0.45, 0.8, 0.65]
                    elif r_pass:
                        eprop_width[e1] = 0.1
                        eprop_color[e1] = [0.0, 0.35, 0.8, 0.65]
                    else:
                        eprop_width[e1] = 0.9
                        eprop_color[e1] = [0.0, 0.8, 0.25, 0.35]
                    edge_weight_g1[e1] = Syn_w
                    edge_type_g1[e1] = 'proj'
                    eprop_type[e1] = 'continuous'
                    edge_count['continuous'] += 1
            elif (r_pass and v_pass and l_pass):
                Syn_w = Syn_proj.continuous_connection_instance_ws[0].weight
                e1 = G1.add_edge(pop_map[pre], pop_map[post])
                if r_pass and v_pass:
                    eprop_width[e1] = Syn_w * 2
                    eprop_color[e1] = [0.0, 0.45, 0.8, 0.65]
                elif r_pass:
                    eprop_width[e1] = Syn_w * 10
                    eprop_color[e1] = [0.0, 0.35, 0.8, 0.65]
                else:
                    eprop_width[e1] = Syn_w * 5
                    eprop_color[e1] = [0.0, 0.8, 0.25, 0.35]
                edge_weight_g1[e1] = Syn_w
                edge_type_g1[e1] = 'Proj'
                eprop_type[e1] = 'continuous'
                edge_count['continuous'] += 1

    # Electrical projections
    for elect_proj in nml_doc.networks[0].electrical_projections:
        pre = elect_proj.presynaptic_population
        post = elect_proj.postsynaptic_population
        if (pre in pop_map and post in pop_map and
                hasattr(elect_proj, 'electrical_connection_instance_ws') and
                len(elect_proj.electrical_connection_instance_ws) > 0):

            Vprefix_pre = get_Vprefix(pre)
            Vprefix_post = get_Vprefix(post)
            Vprob = V_intra if Vprefix_pre == Vprefix_post else V_inter
            v_pass = (np.random.rand() < Vprob)

            Region_pre = get_Region(pre)
            Region_post = get_Region(post)
            Rprob = R_intra if Region_pre == Region_post else R_inter
            r_pass = (np.random.rand() < Rprob)

            layer_pre = get_layer(pre)
            layer_post = get_layer(post)
            Lprob = L_intra if layer_pre == layer_post else L_inter
            l_pass = (np.random.rand() < Lprob)

            inter_module = (Vprefix_pre != Vprefix_post) or (Region_pre != Region_post) or (layer_pre != layer_post)
            if inter_module:
                if (r_pass and v_pass and l_pass and np.random.rand() < 0.1):
                    elect_w = elect_proj.electrical_connection_instance_ws[0].weight
                    e2 = G1.add_edge(pop_map[pre], pop_map[post])
                    if r_pass and v_pass:
                        eprop_width[e2] = elect_w * 5
                        eprop_color[e2] = [1.0, 0.1, 0.1, 0.75]
                    elif r_pass:
                        eprop_width[e2] = elect_w * 8
                        eprop_color[e2] = [1.0, 0.45, 0.0, 0.5]
                    else:
                        eprop_width[e2] = elect_w * 10
                        eprop_color[e2] = [0.8, 0.0, 0.6, 0.45]
                    edge_weight_g1[e2] = elect_w
                    edge_type_g1[e2] = 'Proj'
                    eprop_type[e2] = 'electrical'
                    edge_count['electrical'] += 1
            elif (r_pass and v_pass and l_pass):
                elect_w = elect_proj.electrical_connection_instance_ws[0].weight
                e2 = G1.add_edge(pop_map[pre], pop_map[post])
                if r_pass and v_pass:
                    eprop_width[e2] = elect_w * 5
                    eprop_color[e2] = [1.0, 0.1, 0.1, 0.75]
                elif r_pass:
                    eprop_width[e2] = elect_w * 8
                    eprop_color[e2] = [1.0, 0.45, 0.0, 0.5]
                else:
                    eprop_width[e2] = elect_w * 10
                    eprop_color[e2] = [0.8, 0.0, 0.6, 0.45]
                edge_weight_g1[e2] = elect_w
                edge_type_g1[e2] = 'Proj'
                eprop_type[e2] = 'electrical'
                edge_count['electrical'] += 1

    logging.info(f"Detected {edge_count['continuous']} Syn_proj, {edge_count['electrical']} elect_proj edges")

    # ---------------- Step 2: G2 (inputs) ----------------
    N2 = len(nml_doc.pulse_generators) if hasattr(nml_doc, 'pulse_generators') else 0
    G2 = gt.price_network(N2, directed=True)

    vp_name = G2.new_vp("string")
    vp_type = G2.new_vp("string")
    vp_size = G2.new_vp("double")

    input_map = {}
    input_type_stats = {}
    input_states = {}

    if hasattr(nml_doc, 'pulse_generators') and nml_doc.pulse_generators:
        for pg in nml_doc.pulse_generators:
            v2 = G2.add_vertex()
            vp_name[v2] = pg.id
            vertex_type = get_gen_type(pg.id)
            pg_type = get_input_type(pg.id)
            vp_type[v2] = pg_type
            vp_size[v2] = np.log1p(len(pg.id)) * 2
            input_map[pg.id] = v2
            input_states[vertex_type] = input_states.get(vertex_type, 0) + 1
            input_type_stats[pg_type] = input_type_stats.get(pg_type, 0) + 1

    if hasattr(nml_doc, 'compound_inputs') and nml_doc.compound_inputs:
        for ci in nml_doc.compound_inputs:
            v3 = G2.add_vertex()
            vp_name[v3] = ci.id
            vertex_type = get_gen_type(ci.id)
            ci_type = get_input_type(ci.id)
            vp_type[v3] = ci_type
            vp_size[v3] = np.log1p(len(ci.id)) * 2
            input_map[ci.id] = v3
            input_states[vertex_type] = input_states.get(vertex_type, 0) + 1
            input_type_stats[ci_type] = input_type_stats.get(ci_type, 0) + 1

    if hasattr(nml_doc, 'voltage_clamp_triples') and nml_doc.voltage_clamp_triples:
        for vc in nml_doc.voltage_clamp_triples:
            v4 = G2.add_vertex()
            vp_name[v4] = vc.id
            vertex_type = get_gen_type(vc.id)
            vc_type = get_input_type(vc.id)
            vp_type[v4] = vc_type
            vp_size[v4] = np.log1p(len(vc.id)) * 2
            input_map[vc.id] = v4
            input_states[vertex_type] = input_states.get(vertex_type, 0) + 1
            input_type_stats[vc_type] = input_type_stats.get(vc_type, 0) + 1

    logging.info(f"Detected {len(input_map)} input vertices: {input_type_stats}")
    logging.info(f"input_states: {input_states}")

    ep_name_g2 = G2.new_ep("string")
    ep_type_g2 = G2.new_ep("string")
    ep_width_g2 = G2.new_ep("double")
    ep_color_g2 = G2.new_ep("vector<double>")
    edge_weight_g2 = G2.new_ep("double")
    edge_type_g2 = G2.new_ep("string")

    input_edge_count = {'exc_input': 0, 'inh_input': 0}
    destination_stats = {}
    total_input_edges = 0

    if hasattr(nml_doc.networks[0], 'input_lists') and nml_doc.networks[0].input_lists:
        for ilist in nml_doc.networks[0].input_lists:
            pre = ilist.component
            post = ilist.populations
            if pre not in input_map or post not in pop_map:
                continue
            inputs = ilist.input if isinstance(ilist.input, list) else ([ilist.input] if hasattr(ilist, 'input') else [])
            for input_item in inputs:
                try:
                    destination = getattr(input_item, 'destination', None)
                    destination_stats[destination] = destination_stats.get(destination, 0) + 1
                    input_w = getattr(input_item, 'weight', 1.0)

                    if destination == 'AMPA_NMDA':
                        e3 = G2.add_edge(input_map[pre], pop_map[post])
                        total_input_edges += 1
                        ep_name_g2[e3] = destination
                        ep_type_g2[e3] = "AMPA_NMDA"
                        edge_type_g2[e3] = "exc_input"
                        input_edge_count['exc_input'] += 1
                        edge_weight_g2[e3] = input_w
                        ep_width_g2[e3] = 0.1
                        ep_color_g2[e3] = [1.0, 0.5, 0.0, 0.5]
                    elif destination == 'GABA':
                        e4 = G2.add_edge(input_map[pre], pop_map[post])
                        total_input_edges += 1
                        ep_name_g2[e4] = destination
                        ep_type_g2[e4] = "GABA"
                        edge_type_g2[e4] = "inh_input"
                        input_edge_count['inh_input'] += 1
                        edge_weight_g2[e4] = input_w
                        ep_width_g2[e4] = 0.1
                        ep_color_g2[e4] = [1.0, 0.0, 0.0, 0.5]
                    elif destination == 'GapJ':
                        if get_input_type(pre) == 'exc':
                            e5 = G2.add_edge(input_map[pre], pop_map[post])
                            total_input_edges += 1
                            ep_name_g2[e5] = destination
                            ep_type_g2[e5] = "GapJ"
                            edge_type_g2[e5] = "exc_input"
                            input_edge_count['exc_input'] += 1
                            edge_weight_g2[e5] = input_w
                            ep_width_g2[e5] = 0.1
                            ep_color_g2[e5] = [0.0, 1.0, 0.0, 0.5]
                        else:
                            e6 = G2.add_edge(input_map[pre], pop_map[post])
                            total_input_edges += 1
                            ep_name_g2[e6] = destination
                            ep_type_g2[e6] = "GapJ"
                            edge_type_g2[e6] = "inh_input"
                            input_edge_count['inh_input'] += 1
                            edge_weight_g2[e6] = input_w
                            ep_width_g2[e6] = 0.1
                            ep_color_g2[e6] = [0.0, 0.0, 1.0, 0.5]
                except Exception as ex:
                    logging.warning(f"Failed to add input edge: {ex}")

    logging.info(f"Input edges: {total_input_edges} total ({input_edge_count})")
    logging.info(f"Destination breakdown: {destination_stats}")

    # ---------------- Step 3: Merge U ----------------
    t0 = time.time()
    label1 = G1.new_ep("int", val=0)
    label2 = G2.new_ep("int", val=1)
    U, PS = gt.graph_merge(G1, G2, props={"set": [(label1, label2)]})
    label = PS["set"][0]

    pos = U.new_vp("vector<double>")
    U.vp["pos"] = pos

    # Blockmodels
    state_ndc = gt.minimize_nested_blockmodel_dl(U, state_args=dict(deg_corr=False))
    state_dc = gt.minimize_nested_blockmodel_dl(U, state_args=dict(deg_corr=True))
    state = gt.minimize_nested_blockmodel_dl(U)

    ndc_b = state_ndc.get_levels()[0].get_blocks()
    dc_b = state_dc.get_levels()[0].get_blocks()
    b = state.get_levels()[0].get_blocks()


    logging.info(f"Union graph built in {time.time() - t0:.2f}s: {U.num_vertices()} vertices, {U.num_edges()} edges")

    return {
        "U": U,
        "G1": G1,
        "G2": G2,
        "pos": pos,
        "label": label,
        "vprop_name": vprop_name,
        "vprop_type": vprop_type,
        "vprop_size": vprop_size,
        "vp_name": vp_name,
        "vp_type": vp_type,
        "vp_size": vp_size,
        "edge_weight_g1": edge_weight_g1,
        "edge_weight_g2": edge_weight_g2,
        "edge_type_g1": edge_type_g1,
        "edge_type_g2": edge_type_g2,
        "eprop_color_g1": eprop_color,
        "eprop_color_g2": ep_color_g2,
        "eprop_width_g1": eprop_width,
        "eprop_width_g2": ep_width_g2,
        "pop_map": pop_map,
        "input_map": input_map,
        "state_ndc": state_ndc,
        "state_dc": state_dc,
        "state": state,
        "ndc_b": ndc_b,
        "dc_b": dc_b,
        "b": b
    }