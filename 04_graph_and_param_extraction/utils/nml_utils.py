# nml_utils.py
import logging
from typing import Optional

import numpy as np

# Optional heavy deps: only imported when functions that need them are called
# This avoids import errors if another script doesn't need graph-tool/matplotlib

# Constants
TCs_intralaminar = ["TCRil", "nRTil"]
TCs_matrix = ["TCR", "TCRm", "nRTm"]
TCs_core = ["nRT", "TCRc", "nRTc"]
thalamus = TCs_core + TCs_matrix + TCs_intralaminar

intra_m = {"DAC", "NGCDA", "NGCSA", "HAC", "SLAC", "MC", "BTC", "DBC", "BP", "NGC", "LBC", "NBC", "SBC", "ChC"}
pyr_m = {"PC", "SP", "SS", "TTPC1", "TTPC2", "UTPC", "STPC", "IPC", "BPC", "TPC_L4", "TPC_L1"}

exc_e = {"cADpyr", "TCR", "TCRm", "nRTm"}
inh_e = {"bAC", "bNAC", "cAC", "cNAC", "cSTUT", "cIR", "dNAC", "bSTUT", "dSTUT", "bIR", "TCRil", "nRTil", "nRT", "TCRc", "nRTc"}

layer_list = {"L1", "L23", "L4", "L5", "L6", "thalamus"}
Region_list = {"M2a", "M2b", "M1a", "M1b", "S1a", "S1b"}

# ID parsing helpers (no heavy deps)
def get_pop_type(pop_id: str) -> str:
    if not isinstance(pop_id, str) or pop_id == "":
        return pop_id
    parts = pop_id.split("_") if "_" in pop_id else [pop_id]
    if len(parts) >= 2 and parts[0] in Region_list:
        for exc_type in exc_e:
            if parts[1].startswith(exc_type):
                return "exc"
        for inh_type in inh_e:
            if parts[1].startswith(inh_type):
                return "inh"
    elif len(parts) >= 2 and parts[0] not in Region_list:
        for exc_type in exc_e:
            if parts[0].startswith(exc_type):
                return "exc"
        for inh_type in inh_e:
            if parts[0].startswith(inh_type):
                return "inh"
    elif len(parts) == 1:
        if parts[0] in exc_e:
            return "exc"
        if parts[0] in inh_e:
            return "inh"
    return parts[0] if parts else pop_id


def get_Vprefix(pop_id: str) -> str:
    try:
        if not isinstance(pop_id, str) or pop_id == "":
            return pop_id
        parts = pop_id.split("_") if "_" in pop_id else [pop_id]
        if len(parts) == 1 and parts[0] in thalamus:
            return parts[0]
        if len(parts) == 2 and parts[0] in Region_list and parts[1] in thalamus:
            return parts[1]
        if len(parts) >= 6 and parts[1] in layer_list:
            return "_".join(parts[1:3])
        if len(parts) >= 7 and parts[0] in Region_list and parts[2] in layer_list:
            return "_".join(parts[2:4])
        if len(parts) >= 7 and parts[1] in layer_list:
            return "_".join(parts[2:5])
        return "unknown"
    except Exception as e:
        logging.error(f"Error in get_Vprefix with pop_id {pop_id}: {e}")
        return "unknown"


def get_Region(pop_id: str) -> Optional[str]:
    try:
        if not isinstance(pop_id, str) or pop_id == "":
            return None
        parts = pop_id.split("_") if "_" in pop_id else [pop_id]
        if parts and parts[0] in Region_list:
            return parts[0]
        return None
    except Exception as e:
        logging.error(f"Error in get_Region with pop_id {pop_id}: {e}")
        return None


def get_layer(pop_id: str) -> str:
    try:
        if not isinstance(pop_id, str) or pop_id == "":
            return pop_id
        parts = pop_id.split("_") if "_" in pop_id else [pop_id]
        if len(parts) == 1:
            return "thalamus"
        if len(parts) == 2 and parts[0] in Region_list:
            return "thalamus"
        if len(parts) >= 6 and parts[1] in layer_list:
            return parts[1]
        if len(parts) >= 7 and parts[0] in Region_list:
            return parts[2]
        return "unknown"
    except Exception as e:
        logging.error(f"Error in get_layer with pop_id {pop_id}: {e}")
        return "unknown"


def get_input_type(ilist_id) -> Optional[str]:
    if isinstance(ilist_id, str) and ilist_id:
        if ilist_id.startswith("exc_"):
            return "exc"
        if ilist_id.startswith("inh_"):
            return "inh"
    return None

def get_gen_type(ilist_id: str) -> str:
    if "_PG_" in ilist_id:
        return "pulse_generators"
    if "_ComInp_" in ilist_id:
        return "compound_inputs"
    if "_VC_" in ilist_id:
        return "voltage_clamp_triples"
    return "unknown"


# Graph/layout helpers (graph-tool dependent)
def _ensure_pos_valid(pos_prop, G, min_jitter: float = 1e-3):
    import graph_tool.all as gt

    try:
        if G.num_vertices() == 0:
            return pos_prop
        arr = np.vstack([np.asarray(pos_prop[v]) for v in G.vertices()])
    except Exception:
        arr = None

    if arr is None or arr.size == 0 or not np.isfinite(arr).all():
        new_pos = gt.sfdp_layout(G)
        for v in G.vertices():
            pos_prop[v] = list(new_pos[v])
        return pos_prop

    if np.ptp(arr[:, 0]) == 0.0:
        jitter = np.random.uniform(-min_jitter, min_jitter, size=arr.shape[0])
        for i, v in enumerate(G.vertices()):
            p = list(pos_prop[v])
            p[0] = float(p[0]) + float(jitter[i])
            pos_prop[v] = p

    if np.ptp(arr[:, 1]) == 0.0:
        jitter = np.random.uniform(-min_jitter, min_jitter, size=arr.shape[0])
        for i, v in enumerate(G.vertices()):
            p = list(pos_prop[v])
            p[1] = float(p[1]) + float(jitter[i])
            pos_prop[v] = p

    for i, v in enumerate(G.vertices()):
        pos_prop[v][0] += np.random.normal(0, 1e-6)
        pos_prop[v][1] += np.random.normal(0, 1e-6)

    arr = np.vstack([np.asarray(pos_prop[v]) for v in G.vertices()])
    if np.ptp(arr[:, 0]) == 0.0 or np.ptp(arr[:, 1]) == 0.0:
        new_pos = gt.sfdp_layout(G)
        for v in G.vertices():
            pos_prop[v] = list(new_pos[v])
    return pos_prop


def safe_graph_draw(*args, pos_prop=None, Gref=None, retries: int = 1, **kwargs) -> bool:
    import graph_tool.all as gt

    if pos_prop is not None and Gref is not None:
        _ensure_pos_valid(pos_prop, Gref)
    try:
        gt.graph_draw(*args, pos=pos_prop, **kwargs)
        return True
    except RuntimeError as re:
        logging.warning(f"graph_draw failed with RuntimeError: {re}. Attempting fallback layout.")
        try:
            if Gref is not None and pos_prop is not None:
                new_pos = gt.sfdp_layout(Gref)
                for v in Gref.vertices():
                    pos_prop[v] = list(new_pos[v])
                gt.graph_draw(*args, pos=pos_prop, **kwargs)
            else:
                gt.graph_draw(*args, **kwargs)
            return True
        except Exception as e2:
            logging.error(f"Fallback graph_draw also failed: {e2}")
            return False
    except Exception as e:
        logging.error(f"graph_draw unexpected error: {e}")
        return False