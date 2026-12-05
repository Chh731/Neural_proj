import gc
import os
import logging
import numpy as np
import graph_tool.all as gt
import matplotlib
from pyneuroml.pynml import read_neuroml2_file
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import subprocess
from utils import (get_pop_type, get_Vprefix, get_Region, get_layer, get_input_type, get_gen_type, safe_graph_draw)
from nml_graph_builder import merge_graph

# script env setup (keep this here)
os.environ['GDK_BACKEND'] = 'broadway'
os.environ['GSK_RENDERER'] = 'cairo'
os.environ["OMP_NUM_THREADS"] = "12"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



def create_dynamic_exc_inh_animation(graph, pos, state,vtype_map, 
                                    vertex_fill_color=None,
                                    vertex_color=None, vertex_size=None, 
                                    edge_color=None, 
                                    edge_pen_width=None, 
                                    output_file="animation.gif",
                                    frames=20,
                                    **kwargs):
    # Build state maps on THIS graph
    prev_exc_state = graph.new_vp("int")
    curr_exc_state = graph.new_vp("int")
    prev_inh_state = graph.new_vp("int")
    curr_inh_state = graph.new_vp("int")
    exc_transmited = graph.new_vp("bool")
    inh_transmited = graph.new_vp("bool")
    exc_refractory = graph.new_vp("bool")
    inh_refractory = graph.new_vp("bool")
    ep_color_h = graph.new_ep("vector<double>")

    
    w = gt.max_cardinality_matching(graph, edges=True, heuristic=True, brute_force=True)
    fixed_pos = gt.sfdp_layout(graph, cooling_step=0.99)
    cnorm = matplotlib.colors.Normalize(vmin=-abs(w.fa).max(), vmax=abs(w.fa).max())     
    
    frame_files = []
    for i in range(frames):
        progress = i / frames
        ev = []
        iv = []
        for v in graph.vertices():
            vt = vtype_map[v]
            if get_pop_type(vt) == 'exc' and get_input_type(vt) == 'exc':
                ev.append(v)
            elif get_pop_type(vt) == 'inh' and get_input_type(vt)== 'inh':
                iv.append(v)

        eiv = int(progress * len(ev)) 
        iiv = int(progress * len(iv)) 
        eav = int(progress * 0.7 * len(ev)) 
        iav = int(progress * 0.6 * len(iv)) 
        erv = int(progress * 0.3 * len(ev)) 
        irv = int(progress * 0.4 * len(iv)) 

        exc_refractory.a = False
        exc_transmited.a = False
        inh_refractory.a = False
        inh_transmited.a = False

        for idx, v in enumerate(graph.vertices()):
            vt = vtype_map[v]
            prev_exc_state[v] = 2 # exc_S
            prev_inh_state[v] = 1 # inh_S
            curr_exc_state[v] = prev_exc_state[v]
            curr_inh_state[v] = prev_inh_state[v]
            if get_pop_type(vt) == 'exc' and get_input_type(vt) == 'exc':
                if idx < erv:
                    curr_exc_state[v] = 3
                    exc_refractory[v] = True
                elif idx < eav:
                    curr_exc_state[v] = 4
                    exc_transmited[v] = True
                elif idx < eiv:
                    curr_exc_state[v] = 5
                else:
                    curr_exc_state[v] = 6
            elif get_pop_type(vt) == 'inh' and get_input_type(vt) == 'inh':
                if idx < irv:
                    curr_inh_state[v] = 7
                    inh_refractory[v] = True
                elif idx < iav:
                    curr_inh_state[v] = 8
                    inh_transmited[v] = True
                elif idx < iiv:
                    curr_inh_state[v] = 9
                else:
                    curr_inh_state[v] = 10
            else:
                curr_exc_state[v] = 2
                curr_inh_state[v] = 1

        ee = [e for e in graph.edges() if vtype_map[e.source()] == 'exc' and vtype_map[e.target()] == 'exc']
        ei = [e for e in graph.edges() if vtype_map[e.source()] == 'exc' and vtype_map[e.target()] == 'inh']
        ie = [e for e in graph.edges() if vtype_map[e.source()] == 'inh' and vtype_map[e.target()] == 'exc']
        ii = [e for e in graph.edges() if vtype_map[e.source()] == 'inh' and vtype_map[e.target()] == 'inh']

        eep = int(progress * len(ee) * 0.9) 
        iip = int(progress * len(ii) * 0.9) 
        eip = int(progress * len(ei) * 0.2) 
        iep = int(progress * len(ie) * 0.2) 
        eei = int(progress * len(ee) * 0.5)
        iii = int(progress * len(ii) * 0.5)
        eii = int(progress * len(ei) * 0.4)
        iei = int(progress * len(ie) * 0.3)

        for idx, e in enumerate(graph.edges()):
            if idx < eip:
                ep_color_h[e] = np.random.normal(eav/(2*eip), w.t(lambda x: x + 1), eip)
            elif idx < iep:
                ep_color_h[e] = np.random.normal(iav/(2*iep), w.t(lambda x: x + 1), iep)
            elif idx < eep:
                ep_color_h[e] = np.random.normal(eiv/(2*eep), w.t(lambda x: x + 1), eep)
            elif idx < iip:
                ep_color_h[e] = np.random.normal(iiv/(2*iip), w.t(lambda x: x + 1), iip)
            elif idx < eii:
                ep_color_h[e] = np.random.normal(eav/(2*eii), w.t(lambda x: x + 1), eii)
            elif idx < iei:
                ep_color_h[e] = np.random.normal(iav/(2*iei), w.t(lambda x: x + 1), iei)
            elif idx < eei:
                ep_color_h[e] = np.random.normal(eiv/(2*eei), w.t(lambda x: x + 1), eei)
            elif idx < iii:
                ep_color_h[e] = np.random.normal(iiv/(2*iii), w.t(lambda x: x + 1), iii)
            else:
                ep_color_h[e] = np.random.normal(graph.num_vertices()/(2*graph.num_edges()), w.t(lambda x: x + 1), graph.num_edges())

        frame_file = f"frame_{i:03d}.png"
        gt.graph_draw(
            graph,
            pos=fixed_pos,
            vertex_fill_color=state.s,
            vertex_shape=state.s,
            vertex_color=curr_exc_state if ev else curr_inh_state,
            edge_color=ep_color_h,
            # edge_pen_width=w.t(lambda x: x + 1),
            ecnorm=cnorm,
            ecmap=matplotlib.cm.viridis,
            bg_color=[0.98, 0.98, 0.98, 1],
            output=frame_file,
            output_size=(800, 800)
        )
        frame_files.append(frame_file)

    cmd = ["convert", "-delay", "10", "-loop", "0"] + frame_files + [output_file]
    try:
        subprocess.run(cmd, check=True)
    finally:
        for f in frame_files:
            if os.path.exists(f):
                os.remove(f)
        gc.collect()


def visualize_network(nml_net_file, V_intra, V_inter, R_intra, R_inter, L_intra, L_inter, base_name):
    nml_doc = read_neuroml2_file(nml_net_file)
    # Create output directory if it doesn't exist
    os.makedirs(base_name, exist_ok=True)
    # Call extracted function for Steps 1–3
    graphs = merge_graph(
        nml_doc,
        V_intra=V_intra, V_inter=V_inter,
        R_intra=R_intra, R_inter=R_inter,
        L_intra=L_intra, L_inter=L_inter,
    )

    U = graphs["U"]
    pos = graphs["pos"]
    label = graphs["label"]
    state_ndc = graphs["state_ndc"]
    state_dc = graphs["state_dc"]

    # Compute layout if not already done nicely
    pos = gt.sfdp_layout(U, pos=pos,
                         C=30.0, K=5.0, p=5.0, gamma=0.005,
                         theta=0.5, max_iter=5000, mu=10,
                         weighted_coarse=True, cooling_step=0.995)
    U.vp["pos"] = pos
    U = gt.price_network(U.num_vertices(), directed=True)  
    try:
        state_new = gt.minimize_nested_blockmodel_dl(U)
        b = state_new.get_levels()[0].get_blocks()
    except Exception as e:
        logging.warning(f"Blockmodel on price network failed: {e}")
        b = U.new_vp("int", val=0)
    w = U.new_ep("double")
    
    ################################################################################################################
    U1 = gt.GraphView(U.copy(),directed=False)
    gt.remove_parallel_edges(U1)
    f = np.eye(4) * 0.1
    state_graph = gt.PottsGlauberState(U1, f)
    state_graph.iterate_async(niter=1000 * U1.num_vertices())
    gt.graph_draw(U1, gt.sfdp_layout(U1, cooling_step=0.99),  
                    vertex_fill_color=state_graph.s, 
                    vertex_shape=state_graph.s, output_size=(800, 800), 
                    ecmap=matplotlib.cm.Set3, # edge_color=w, edge_pen_width=w.t(lambda x: 1 + x), 
                    bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/graph.png")
    create_dynamic_exc_inh_animation(U1, gt.sfdp_layout(U1, cooling_step=0.99), state_graph,
                                        vtype_map=state_graph.s, vertex_fill_color=state_graph.s,
                                        vertex_color=gt.perfect_prop_hash([state_graph.s])[0], vertex_size=gt.perfect_prop_hash([state_graph.s])[0],
                                        # edge_color=label, edge_pen_width=w.t(lambda x: 1 + x),
                                        output_file=f"{base_name}/graph.gif", 
                            )
    #########################################
    kcore = gt.kcore_decomposition(gt.GraphView(U, vfilt=gt.label_largest_component(U)))
    state_kcore = gt.NormalState(U, sigma=int(0.001), w=-100)
    state_kcore.iterate_sync(niter=1000)
    gt.graph_draw(U, gt.sfdp_layout(U, cooling_step=0.99), vertex_fill_color=kcore, 
                    vertex_shape=state_kcore.s,output_size=(800, 800),
                    ecmap=matplotlib.cm.Set3, # edge_color=w, edge_pen_width=w.t(lambda x: 1 + x), 
                    bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/kcore.png")
    create_dynamic_exc_inh_animation(U, gt.sfdp_layout(U, cooling_step=0.99), state_kcore,
                                        vtype_map=state_kcore.s,  vertex_fill_color=state_kcore.s,
                                        vertex_color=gt.perfect_prop_hash([state_kcore.s])[0], vertex_size=gt.perfect_prop_hash([state_kcore.s])[0],
                                        # edge_color=label, edge_pen_width=w.t(lambda x: 1 + x),
                                        output_file=f"{base_name}/kcore.gif",
                                    )
    try:
        similarity = gt.vertex_similarity(gt.GraphView(U, reversed=True),"inv-log-weight")
        # color = G.new_vp("double")
        # color.a = similarity[0].a
        state_sim = gt.CIsingGlauberState(U, beta=.2)
        state_sim.iterate_async(niter=1000 * U.num_vertices())
        gt.graph_draw(U, gt.sfdp_layout(U, cooling_step=0.99), vertex_fill_color=state_sim.s,# vertex_text=G.vertex_index,
                        vertex_shape=gt.perfect_prop_hash([state_sim.s])[0],output_size=(800, 800),
                        # ecmap=matplotlib.cm.Set3, # edge_color=w, edge_pen_width=w.t(lambda x: x + 1), 
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/similarity.png")
        create_dynamic_exc_inh_animation(U, gt.sfdp_layout(U, cooling_step=0.99), state_sim,
                                            vtype_map=state_sim.s, vertex_fill_color=state_sim.s,
                                            vertex_color=gt.perfect_prop_hash([state_sim.s])[0], vertex_size=gt.perfect_prop_hash([state_sim.s])[0],
                                            # edge_color=label, edge_pen_width=w.t(lambda x: 0.1 + 0.5 * x),
                                            output_file=f"{base_name}/similarity.gif",
                                        )   
    except Exception as e:
        logging.info(f"[WARNING] Failed to calculate vertex similarity: {e}")        
    #############################################################################################################################
    return

if __name__ == "__main__":
    nml_net_files = [
        "net_files/C2T.net.nml",
        "net_files/CT.net.nml",
        "net_files/CTC.net.nml",
        "net_files/iC.net.nml",
        "net_files/iT.net.nml",
        "net_files/IT.net.nml",
        "net_files/M1a_M1b.net.nml",
        "net_files/M1a_S1a_S1b_M1b.net.nml",
        "net_files/M1a_S1a.net.nml",
        "net_files/M1a.net.nml",
        "net_files/M1b_M2b.net.nml",
        "net_files/M1b.net.nml",
        "net_files/M2a_M1a_M1b_M2b.net.nml",
        "net_files/M2a_M1a_S1a_S1b_M1b_M2b.net.nml",
        "net_files/M2a_M1a_S1a.net.nml",
        "net_files/M2a_M1a.net.nml",
        "net_files/M2a_M2b.net.nml",
        "net_files/M2a.net.nml",
        "net_files/M2b.net.nml",
        "net_files/PT.net.nml",
        "net_files/S1a_S1b.net.nml",
        "net_files/S1a.net.nml",
        "net_files/S1b_M1b_M2b.net.nml",
        "net_files/S1b_M1b.net.nml",
        "net_files/S1b.net.nml",
        "net_files/T2C.net.nml",
        "net_files/TC2CT.net.nml",
        "net_files/TC2IT2PTCT.net.nml",
        "net_files/TC2IT4_IT2CT.net.nml",
        "net_files/TC2PT.net.nml"
    ]
    for nml_net_file in nml_net_files:
        base_name = nml_net_file.split('.')[0]
        visualize_network(nml_net_file, 
                            R_intra=0.5, R_inter=0.5, 
                            V_intra=0.5, V_inter=0.5,
                            L_intra=0.5, L_inter=0.5,
                            base_name=base_name)
        for graph_type in ['graph', 'kcore', 'similarity']:
                file_name = f"{base_name}/{graph_type}.png"
                if os.path.exists(file_name):
                    print(f"File '{file_name}' size: {os.path.getsize(file_name)/(1024*1024):.2f} MB")
                else:
                    print(f"File '{file_name}' not found")


