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
import time
# script env setup (keep this here)
os.environ['GDK_BACKEND'] = 'broadway'
os.environ['GSK_RENDERER'] = 'cairo'
os.environ["OMP_NUM_THREADS"] = "12"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def visualize_network(nml_net_file, V_intra, V_inter, R_intra, R_inter, L_intra, L_inter, base_name):
    nml_doc = read_neuroml2_file(nml_net_file)
    # Create output directory if it doesn't exist
    os.makedirs(base_name, exist_ok=True)
    t0 = time.time()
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
    state = graphs["state"]

    
    # Compute layout if not already done nicely
    pos = gt.sfdp_layout(U, pos=pos,
                         C=30.0, K=5.0, p=5.0, gamma=0.005,
                         theta=0.5, max_iter=5000, mu=10,
                         weighted_coarse=True, cooling_step=0.995)
    U.vp["pos"] = pos
    U = gt.price_network(U.num_vertices(), directed=True)  # Recreate U to ensure it's a proper graph-tool graph
    logging.info(f"Layout done in {time.time()-t0:.2f}s | U: {U.num_vertices()}v, {U.num_edges()}e")
    #############################################################################################################################
    t0 = time.time()
    try:
        state_u = gt.minimize_nested_blockmodel_dl(U, state_args=dict(deg_corr=True))
        levels = state_u.get_levels()
        if levels:
            b_u = levels[0].get_blocks()
        else:
            b_u = U.new_vp("int", val=0)
    except Exception as e:
        logging.warning(f"Nested blockmodel failed: {e}")
        b_u = U.new_vp("int", val=0)
    logging.info(f"Blockmodel done in {time.time()-t0:.2f}s")

    w = U.new_ep("double")
    deg = U.degree_property_map("in")
    deg.a = 4 * (np.sqrt(deg.a) * 0.5 + 0.4)
    ebet = gt.betweenness(U)[1]
    ebet.a /= ebet.a.max() / 10.
    eorder = ebet.copy()
    eorder.a *= -1
    control = U.new_ep("vector<double>")
    for e in U.edges():
        d = np.sqrt(sum((pos[e.source()].a - pos[e.target()].a) ** 2)) / 5
        control[e] = [0.3, d, 0.7, d]
    if U.num_edges() > 0:
        w.a = np.random.rand(U.num_edges())
        w.a /= (w.a.max() + 1e-12) if w.a.size else 1.0
    # Eigenvector centrality
    try:
        ee1, x1 = gt.eigenvector(U, epsilon=1e-10, max_iter=10**7)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(x1, mi=5, ma=15),
                        vorder=x1, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet,edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/eigenvector.png")
    except Exception as e:
        logging.warning(f"eigenvector failed: {e}")

    # Katz
    try:
        x2 = gt.katz(U, weight=w, alpha=0.01)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(x2, mi=5, ma=15),
                        vorder=x2, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/katz.png")
    except Exception as e:
        logging.warning(f"katz failed: {e}; falling back to in-degree")
        x2 = U.degree_property_map("in")
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(x2, mi=5, ma=15),
                        vorder=x2, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/katz.png")

    # HITS (robust)
    try:
        lam, x3, y3 = gt.hits(U, epsilon=1e-10, max_iter=10**7)
        if not (np.isfinite(lam) and lam != 0.0):
            raise RuntimeError("degenerate eigenvalue")
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(x3, mi=5, ma=15),
                        vorder=x3, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/hitsX.png")
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(y3, mi=5, ma=15),
                        vorder=y3, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/hitsY.png")
    except Exception as e:
        logging.warning(f"HITS failed: {e}; skipping hits plots")

    # Eigentrust / trust transitivity (optional, can be slow on large graphs)
    try:
        X4 = gt.eigentrust(U, w)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(X4, mi=5, ma=15),
                        vorder=X4, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/eigentrust.png")
    except Exception as e:
        logging.warning(f"eigentrust failed: {e}; falling back to pagerank")
        X4 = gt.pagerank(U, weight=w)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(X4, mi=5, ma=15),
                        vorder=X4, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/eigentrust.png")

    try:
        src = U.vertex(0)
        X5 = gt.trust_transitivity(U, w, source=src)  # use vertex 0 safely
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(X5, mi=5, ma=15),
                        vorder=X5, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/trust_transitivity.png")
    except Exception as e:
        logging.warning(f"trust_transitivity failed: {e}")

    # Pagerank
    try:
        x6 = gt.pagerank(U, weight=w)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), 
                        vertex_fill_color=deg,
                        vertex_size=gt.prop_to_size(x6, mi=5, ma=15),
                        vorder=x6, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        edge_pen_width=w.t(lambda x: 0.5 * x + 0.1),
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/pagerank.png")
    except Exception as e:
        logging.warning(f"pagerank failed: {e}")

    # Betweenness
    try:
        vp, ep = gt.betweenness(U)
        gt.graph_draw(U, pos=gt.sfdp_layout(U, cooling_step=0.99), vertex_fill_color=vp,
                        vertex_size=gt.prop_to_size(vp, mi=5, ma=15),
                        edge_pen_width=gt.prop_to_size(ep, mi=0.2, ma=2),
                        vorder=vp, 
                        vertex_shape=gt.perfect_prop_hash([b_u])[0],
                        edge_color=ebet, edge_control_points=control,
                        bg_color=[0.98, 0.98, 0.98, 1], output=f"{base_name}/betweenness.png")
    except Exception as e:
        logging.warning(f"betweenness failed: {e}")

    return
    



if __name__ == "__main__":
    nml_net_files = [
        # "net_files/C2T.net.nml",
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
        metric_names = [
            'eigenvector', 'katz', 'hitsX', 'hitsY','eigentrust', 'trust_transitivity', 'pagerank', 'pagerank_pers','betweenness'
        ]
        file_paths = []
        for metric in metric_names:
            file_name = f"{base_name}/{metric}.png"
            file_paths.append(file_name)

        for file_path in file_paths:
            if os.path.exists(file_path):
                print(f"File '{file_path}' size: {os.path.getsize(file_path)/(1024*1024):.2f} MB")
            else:
                print(f"File '{file_path}' not found")

