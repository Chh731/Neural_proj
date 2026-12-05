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


def animate_hierarchy(state, output_gif, frames=5, sweeps_per_frame=50, **draw_kwargs):
    frame_files = []
    for i in range(frames):
        for j in range(sweeps_per_frame):
            state.multiflip_mcmc_sweep(niter=10)
        frame_file = f"hierarchy_frame_{i:03d}.png"
        state.draw(output=frame_file, **draw_kwargs)
        frame_files.append(frame_file)
    # Create GIF
    cmd = ["convert", "-delay", "10", "-loop", "0"] + frame_files + [output_gif]
    subprocess.run(cmd, check=True)
    # Clean up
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
    state = graphs["state"]

    
    # Compute layout if not already done nicely
    pos = gt.sfdp_layout(U, pos=pos,
                         C=30.0, K=5.0, p=5.0, gamma=0.005,
                         theta=0.5, max_iter=5000, mu=10,
                         weighted_coarse=True, cooling_step=0.995)
    U.vp["pos"] = pos

    # Draw hierarchies
    if state_ndc is not None:
        gt.mcmc_equilibrate(state_ndc, wait=10, mcmc_args=dict(niter=10))
        for i in range(5):
            for j in range(200):
                state_ndc.multiflip_mcmc_sweep(niter=10)
        state_ndc.draw(
            bg_color=[0.98, 0.98, 0.98, 1],
            output=f"{base_name}/ndc_hierarchy.png",
            empty_branches=False,
        )
        animate_hierarchy(state_ndc, output_gif=f"{base_name}/ndc_hierarchy.gif",
                          frames=5, sweeps_per_frame=50, bg_color=[0.98, 0.98, 0.98, 1])

    if state_dc is not None:
        gt.mcmc_equilibrate(state_dc, wait=10, mcmc_args=dict(niter=10))
        for i in range(5):
            for j in range(200):
                state_dc.multiflip_mcmc_sweep(niter=10)
        state_dc.draw(
            bg_color=[0.98, 0.98, 0.98, 1],
            output=f"{base_name}/dc_hierarchy.png",
            empty_branches=False,
        )
        animate_hierarchy(state_dc, output_gif=f"{base_name}/dc_hierarchy.gif",
                          frames=5, sweeps_per_frame=50, bg_color=[0.98, 0.98, 0.98, 1])

    if state is not None:
        gt.mcmc_equilibrate(state, wait=10, mcmc_args=dict(niter=10))
        for i in range(5):
            for j in range(200):
                state.multiflip_mcmc_sweep(niter=10)
        state.draw(
            bg_color=[0.98, 0.98, 0.98, 1],
            output=f"{base_name}/hierarchy.png",
            empty_branches=False,
        )
        animate_hierarchy(state, output_gif=f"{base_name}/hierarchy.gif",
                            frames=5, sweeps_per_frame=50, bg_color=[0.98, 0.98, 0.98, 1])

    ###############################################################################
    U1 = gt.GraphView(U.copy(), directed=True)
    state_nested = gt.NestedBlockState(U1) # creates a state with an initial single-group hierarchy of depth ceil(log2(g.num_vertices()).
    gt.mcmc_equilibrate(state_nested, wait=1000, mcmc_args=dict(niter=10)) # equilibrate the Markov chain
    bs = [] # Initialize bs as a local list within the function
    def collect_partitions(s):
        nonlocal bs  # Use nonlocal to modify the bs from the enclosing scope
        bs.append(s.get_bs())  # Collect the partition state
    gt.mcmc_equilibrate(state_nested, force_niter=100, mcmc_args=dict(niter=10), callback=collect_partitions)
    
    # Ensure bs is a proper list of partitions for ModeClusterState
    if not bs or len(bs) == 0:
        print("Warning: No partitions collected, exiting...")
        return
    
    #--------------------------------------------------------------------#
    pmode = gt.PartitionModeState(bs, nested=True, converge=True)  # Disambiguate partitions 
    pv = pmode.get_marginal(U1) # obtain marginals
    bs_p = pmode.get_max_nested() # Get consensus estimate - store in different variable
    state_nested = state_nested.copy(bs=bs_p)
    state_nested.draw(vertex_shape="pie", vertex_pie_fractions=pv, bg_color=[1, 1, 1, 1], output=f'{base_name}_lesmis-nested-sbm-marginals.png')    


if __name__ == "__main__":
    nml_net_files = [
        # "net_files/C2T.net.nml",
        # "net_files/CT.net.nml",
        # "net_files/CTC.net.nml",
        "net_files/iC.net.nml",
        # "net_files/iT.net.nml",
        # "net_files/IT.net.nml",
        # "net_files/M1a_M1b.net.nml",
        # "net_files/M1a_S1a_S1b_M1b.net.nml",
        # "net_files/M1a_S1a.net.nml",
        # "net_files/M1a.net.nml",
        # "net_files/M1b_M2b.net.nml",
        # "net_files/M1b.net.nml",
        # "net_files/M2a_M1a_M1b_M2b.net.nml",
        # "net_files/M2a_M1a_S1a_S1b_M1b_M2b.net.nml",
        # "net_files/M2a_M1a_S1a.net.nml",
        # "net_files/M2a_M1a.net.nml",
        # "net_files/M2a_M2b.net.nml",
        # "net_files/M2a.net.nml",
        # "net_files/M2b.net.nml",
        # "net_files/PT.net.nml",
        # "net_files/S1a_S1b.net.nml",
        # "net_files/S1a.net.nml",
        # "net_files/S1b_M1b_M2b.net.nml",
        # "net_files/S1b_M1b.net.nml",
        # "net_files/S1b.net.nml",
        # "net_files/T2C.net.nml",
        # "net_files/TC2CT.net.nml",
        # "net_files/TC2IT2PTCT.net.nml",
        # "net_files/TC2IT4_IT2CT.net.nml",
        # "net_files/TC2PT.net.nml"
    ]
    
    file_paths = []
    subtype = ['dc_hierarchy','ndc_hierarchy', 'hierarchy','lesmis-nested-sbm-marginals']
    filetypes = ['png','gif']
    
    for nml_net_file in nml_net_files:
        base_name = nml_net_file.split('.')[0]
        visualize_network(nml_net_file, V_intra=0.5, V_inter=0.5, R_intra=0.5,  R_inter=0.5, L_intra=0.5, L_inter=0.5, base_name=base_name)
        if subtype == 'lesmis-nested-sbm-marginals':
            file_name = f"{base_name}/{subtype}.png"
            file_paths.append(file_name)
        elif subtype in ['dc_hierarchy','ndc_hierarchy', 'hierarchy']:
            for filetype in filetypes:
                file_name = f"{base_name}/{subtype}.{filetype}"
                file_paths.append(file_name)

                
    for file_path in file_paths:
        if os.path.exists(file_path):
            logging.info(f"File '{file_path}' size: {os.path.getsize(file_path)/(1024*1024):.2f} MB")
        else:
            logging.info(f"File '{file_path}' not found")