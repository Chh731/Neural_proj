from pyneuroml.lems import LEMSSimulation
from neuroml import Network
from neuroml.utils import component_factory
from pyneuroml import pynml
from pyneuroml.lems import LEMSSimulation
from pyneuroml.pynml import write_neuroml2_file, read_neuroml2_file,validate_neuroml2
from pyneuroml.analysis import generate_current_vs_frequency_curve
from tqdm import tqdm
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import glob
plt.rcParams['figure.figsize'] = [15, 10]  # Increase figure size significantly
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 12


PT_CELL_TYPES = ["PC", "SP", "SS", "TTPC1", "TTPC2", "UTPC", "STPC", "IPC", "BPC", "TPC_L4", "TPC_L1"]
stut_prefix = ["cADpyr229", "cADpyr230", "cADpyr231", "cADpyr232"]
PT_cell_files = []
for cell_file in sorted(glob.glob(f"{stut_prefix}*.cell.nml")):
    if any(cell_type in cell_file for cell_type in PT_CELL_TYPES):
        PT_cell_files.append(cell_file)
        
# Process cells with progress bar
for nml_cell_file in tqdm(PT_cell_files, desc="Processing cells"):
    plt.figure(figsize=(15, 10))
    nml_doc = pynml.read_neuroml2_file(nml_cell_file)
    base_name = nml_cell_file.split('.')[0]
    generate_current_vs_frequency_curve(
        nml_cell_file,
        nml_doc.cells[0].id,
        start_amp_nA=0.2,
        end_amp_nA=1.0,
        step_nA=0.05,
        pre_zero_pulse=0,
        post_zero_pulse=20,
        dt=0.01,
        analysis_duration=200,
        spike_threshold_mV=-80.0,
        font_size=12,
        plot_voltage_traces=True,
        plot_iv=True,
        save_if_figure_to=f"{base_name}_if.png",
        save_iv_figure_to=f"{base_name}_iv.png",
        save_voltage_traces_to=f"{base_name}_traces.png",
        simulator='jNeuroML_NEURON',
        title_above_plot=True)
    plt.clf()
    plt.close()