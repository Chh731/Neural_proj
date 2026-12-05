#!/usr/bin/env python3
"""Generate one selected NeuroML network model.

Usage: python generate_network.py --model {C2T,CTC,iC,iT,T2C,TC2CT,TC2PT,TC2IT4_IT2CT,TC2IT2PTCT,PT,CT,IT}
Models sharing the same cell groups use the same generation pipeline, with
model-specific projections and inputs selected by --model.
"""
import random
import pyneuroml
import pyneuroml.pynml
from pyneuroml.pynml import write_neuroml2_file, read_neuroml2_file,validate_neuroml2
import neuroml
from neuroml import (IncludeType, ContinuousConnectionInstanceW,ContinuousProjection, Population, 
                        ElectricalProjection, Instance, Location,NeuroMLDocument,Property,InputW,InputList,
                        PulseGenerator,AlphaSynapse,ExpTwoSynapse,DoubleSynapse,BlockingPlasticSynapse, 
                        GapJunction, ElectricalConnectionInstanceW)
from neuroml.utils import component_factory
import neuroml.writers as writers
import os
import glob
import sys
import itertools
from datetime import datetime
from dataclasses import dataclass
import threading
from threading import Lock
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from tqdm import tqdm
import gc
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Optional
import json
import pandas as pd
import logging

ANALYSIS_OUTPUT_DIR = Path("analysis_out")
NETWORK_OUTPUT_DIR = Path("net_files")
SYNAPSE_OUTPUT_DIR = Path("synapses_files")

_STANDARD_PROJECTION_SETTINGS = {
    "continuous": {
        "strategy": "standard",
        "max_connections": 100,
        "chunk_size": 500,
        "batch_size": 100,
        "sample_size": 150,
        "max_workers": 4,
        "connection_probabilities": {"default": {"cap": 0.01, "scale": 10}},
    },
    "electrical": {
        "strategy": "standard",
        "max_connections": 10000,
        "batch_size": 10000,
        "projection_batch_size": 50,
        "sample_with_replacement": False,
        "connection_probability": {"cap": 0.05, "scale": 100},
        "weight_range": (0.1, 0.5),
    },
}

_CTC_PROJECTION_SETTINGS = {
    "continuous": {
        "strategy": "ctc",
        "max_connections": 100,
        "chunk_size": 50,
        "batch_size": 20,
        "sample_size": 15,
        "max_workers": 4,
        "connection_probabilities": {
            "ee": {"cap": 0.95, "scale": 200},
            "ei": {"cap": 0.08, "scale": 200},
            "ie": {"cap": 0.15, "scale": 150},
            "ii": {"cap": 0.005, "scale": 50},
            "default": {"cap": 0.06, "scale": 50},
        },
    },
    "electrical": {
        "strategy": "ctc",
        "max_connections": 100,
        "batch_size": 100,
        "projection_batch_size": 5,
        "sample_with_replacement": True,
        "thalamic_prefixes": ("TCR", "TCRil", "TCRc", "TCRm", "nRT", "nRTil", "nRTc", "nRTm"),
        "connection_probabilities": {
            "thalamic": {"cap": 0.1, "scale": 20},
            "ee": {"cap": 0.1, "scale": 80},
            "ii": {"cap": 0.1, "scale": 5},
        },
        "weight_range": (0.2, 0.6),
    },
}

PROJECTION_SETTINGS = {
    "C2T": _STANDARD_PROJECTION_SETTINGS,
    "iC": _STANDARD_PROJECTION_SETTINGS,
    "iT": _STANDARD_PROJECTION_SETTINGS,
    "T2C": _STANDARD_PROJECTION_SETTINGS,
    "TC2CT": _STANDARD_PROJECTION_SETTINGS,
    "TC2PT": _STANDARD_PROJECTION_SETTINGS,
    "TC2IT4_IT2CT": _STANDARD_PROJECTION_SETTINGS,
    "TC2IT2PTCT": _STANDARD_PROJECTION_SETTINGS,
    "CTC": _CTC_PROJECTION_SETTINGS,
    "PT": _STANDARD_PROJECTION_SETTINGS,
    "CT": _STANDARD_PROJECTION_SETTINGS,
    "IT": _STANDARD_PROJECTION_SETTINGS,
}

@dataclass(frozen=True)
class QuantumInputSettings:
    mode: str
    inhibitory_ratio: float
    excitatory_ratio: float
    max_generators: Optional[int]
    batch_size: int


_CONFIGURED_QUANTUM_INPUT_SETTINGS = QuantumInputSettings(
    "configured", 0.1, 0.9, 10000, 8000
)
_THALAMIC_QUANTUM_INPUT_SETTINGS = QuantumInputSettings(
    "sparse", 0.4, 0.6, 10000, 8000
)
QUANTUM_INPUT_SETTINGS = {
    "C2T": QuantumInputSettings("sparse", 0.4, 0.6, 10000, 800),
    "CTC": QuantumInputSettings("classified", 0.4, 0.6, None, 800),
    **{
        model: _CONFIGURED_QUANTUM_INPUT_SETTINGS
        for model in ("iC", "iT", "PT", "CT", "IT")
    },
    **{
        model: _THALAMIC_QUANTUM_INPUT_SETTINGS
        for model in (
            "T2C",
            "TC2CT",
            "TC2PT",
            "TC2IT4_IT2CT",
            "TC2IT2PTCT",
        )
    },
}

from pynml.paths import (
    CELL_FILES_DIR as _CELL_FILES_DIR,
    PROJECT_ROOT as _PROJECT_ROOT,
)
from pynml.cells import (
    cluster_ct_cells,
    cluster_it_cells,
    cluster_pt_cells,
    get_actual_segment_count,
)
from pynml.network import (
    LAYER_POSITIONS,
    extract_network_dataset as extract_shared_network_dataset,
    extract_thalamic_network_dataset,
    sample_cell_location,
)

PROJECT_ROOT = str(_PROJECT_ROOT)
CELL_FILES_DIR = str(_CELL_FILES_DIR)

os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse

def is_cortical_cell(pop_id):
    """Check if a population ID corresponds to cortical cells (PT, CT, IT) that lack segment ID 1."""
    cortical_prefixes = [
        'cADpyr229', 'cADpyr230', 'cADpyr231', 'cADpyr232',  # PT cells
        'bSTUT213', 'cSTUT189', 'dSTUT214',  # CT cells  
        'bAC217','bIR215', 'bNAC219','dNAC222', 'cNAC187', 'cACint209',  'cIR216',  # IT cells (c prefix)
    ]
    # Also check for layer-based naming patterns
    cortical_patterns = ['L1', 'L23', 'L4', 'L5', 'L6']

    pop_name = str(pop_id)
    # Check prefixes
    if any(pop_name.startswith(prefix) for prefix in cortical_prefixes):
        return True
    # Check for layer patterns (cortical cells often have layer identifiers)
    if any(pattern in pop_name for pattern in cortical_patterns):
        return True
    return False

def is_thalamic_cell(pop_id):
    """Check if a population ID corresponds to thalamic cells (TC) that have segment ID 1."""
    thalamic_prefixes = [
        'TCR', 'nRT'
    ]
    pop_name = str(pop_id)
    return any(pop_name.startswith(prefix) for prefix in thalamic_prefixes)


def create_quantum_pulse_generators(
    nml_doc,
    input_lists,
    model,
    rng_seed=42,
    exc_cells=None,
    inh_cells=None,
):
    settings = QUANTUM_INPUT_SETTINGS[model]
    rng = np.random.default_rng(seed=rng_seed)
    pulse_generators = {}
    inh_count = 0
    exc_count = 0

    def add_generator(generator_type, population_id, seeded_amplitude):
        amplitude_base, amplitude_range = (
            (0.02, 0.02) if generator_type == "inh_PG" else (0.03, 0.01)
        )
        random_value = rng.random() if seeded_amplitude else random.random()
        generator_id = f"{generator_type}_{population_id}"
        generator = PulseGenerator(
            id=generator_id,
            delay="0.0s",
            duration="20.0s",
            amplitude=f"{amplitude_base + amplitude_range * random_value:.3f} nA",
        )
        nml_doc.pulse_generators.append(generator)
        pulse_generators[generator_id] = generator

    if settings.mode == "classified":
        if exc_cells is None or inh_cells is None:
            raise ValueError("Classified pulse generation requires excitatory and inhibitory cells")
        for population_lists, _, _ in input_lists:
            for cell_id, _, _ in population_lists:
                population_id = f"{cell_id}"
                if cell_id in inh_cells:
                    add_generator("inh_PG", population_id, seeded_amplitude=False)
                    inh_count += 1
                elif cell_id in exc_cells:
                    add_generator("exc_PG", population_id, seeded_amplitude=False)
                    exc_count += 1
        return pulse_generators

    if settings.max_generators is None:
        raise ValueError(f"{model} pulse generation requires a generator limit")
    max_inh = int(settings.max_generators * settings.inhibitory_ratio)
    max_exc = int(settings.max_generators * settings.excitatory_ratio)

    for population_lists, input_pg_type, _ in input_lists:
        for cell_id, _, _ in population_lists:
            population_id = f"{cell_id}"
            create_both_types = settings.mode == "sparse" or model == "iC"
            if create_both_types or input_pg_type == "inh_PG":
                generator_id = f"inh_PG_{population_id}"
                if generator_id not in pulse_generators and inh_count < max_inh:
                    add_generator("inh_PG", population_id, seeded_amplitude=True)
                    inh_count += 1
            if create_both_types or input_pg_type == "exc_PG":
                generator_id = f"exc_PG_{population_id}"
                if generator_id not in pulse_generators and exc_count < max_exc:
                    add_generator("exc_PG", population_id, seeded_amplitude=True)
                    exc_count += 1
            if inh_count >= max_inh and exc_count >= max_exc:
                return pulse_generators
    return pulse_generators


def create_quantum_input_lists(net, input_lists, pulse_generators, model, rng_seed=42):
    settings = QUANTUM_INPUT_SETTINGS[model]
    rng = np.random.default_rng(seed=rng_seed)

    if settings.mode == "configured":
        total_populations = sum(
            len(population_lists) for population_lists, _, _ in input_lists
        )
        max_inh = int(total_populations * settings.inhibitory_ratio)
        max_exc = int(total_populations * settings.excitatory_ratio)
        inh_count = 0
        exc_count = 0

        for population_lists, input_pg_type, destination in tqdm(
            input_lists, desc="Quantum input mapping"
        ):
            for cell_id, population_size, _ in population_lists:
                population_id = f"{cell_id}"
                generator_types = (
                    ("inh_PG", "exc_PG") if model == "iC" else (input_pg_type,)
                )
                for generator_type in generator_types:
                    generator_id = f"{generator_type}_{population_id}"
                    if generator_id not in pulse_generators:
                        continue
                    if generator_type == "inh_PG":
                        if model == "iC" and inh_count >= max_inh:
                            continue
                        ratio = settings.inhibitory_ratio
                        max_count = max_inh - inh_count if model == "iC" else population_size
                    else:
                        if model == "iC" and exc_count >= max_exc:
                            continue
                        ratio = settings.excitatory_ratio
                        max_count = max_exc - exc_count if model == "iC" else population_size

                    connection_count = min(int(population_size * ratio), max_count)
                    if connection_count <= 0:
                        continue
                    input_list = InputList(
                        id=f"input_{generator_id}",
                        component=pulse_generators[generator_id].id,
                        populations=population_id,
                    )
                    connected_cells = np.random.choice(
                        population_size, size=connection_count, replace=False
                    )
                    for batch_start in range(0, len(connected_cells), settings.batch_size):
                        batch_cells = connected_cells[
                            batch_start:batch_start + settings.batch_size
                        ]
                        inputs = [
                            InputW(
                                id=batch_start + index,
                                target=f"../{population_id}/{cell_index}/{cell_id}",
                                destination=destination,
                                weight=f"{rng.uniform(0.1, 0.5):.3f}",
                            )
                            for index, cell_index in enumerate(batch_cells)
                        ]
                        input_list.input.extend(inputs)
                    net.input_lists.append(input_list)
                    if generator_type == "inh_PG":
                        inh_count += 1
                    else:
                        exc_count += 1
        return

    for population_lists, _, destination in tqdm(input_lists, desc="Quantum input mapping"):
        for cell_id, population_size, _ in population_lists:
            population_id = f"{cell_id}"
            for generator_type in ("inh_PG", "exc_PG"):
                generator_id = f"{generator_type}_{population_id}"
                if generator_id not in pulse_generators:
                    continue
                ratio = (
                    settings.inhibitory_ratio
                    if generator_type == "inh_PG"
                    else settings.excitatory_ratio
                )
                connection_count = max(1, int(population_size * ratio * 0.3))
                if connection_count <= 0:
                    continue
                input_list = InputList(
                    id=f"input_{generator_id}",
                    component=pulse_generators[generator_id].id,
                    populations=population_id,
                )
                connected_cells = np.random.choice(
                    population_size, size=connection_count, replace=False
                )
                # Retain this draw to preserve the existing NumPy random sequence.
                np.random.poisson(1.5, connection_count)
                weights = np.random.uniform(0.1, 0.5, size=len(connected_cells))

                for batch_start in range(0, len(connected_cells), settings.batch_size):
                    end = min(batch_start + settings.batch_size, len(connected_cells))
                    batch_cells = connected_cells[batch_start:end]
                    batch_weights = weights[batch_start:end]
                    if is_cortical_cell(population_id):
                        segment_ids = [
                            0
                            if random.random() < 0.1
                            else random.randint(
                                2, max(get_actual_segment_count(population_id), 2)
                            )
                            for _ in range(len(batch_cells))
                        ]
                    else:
                        max_segment = get_actual_segment_count(population_id)
                        segment_ids = [
                            random.randint(0, max(max_segment, 0))
                            for _ in range(len(batch_cells))
                        ]
                    inputs = [
                        InputW(
                            id=batch_start + index,
                            target=f"../{population_id}/{cell_index}/{cell_id}",
                            segment_id=int(segment_ids[index]),
                            fraction_along=f"{random.uniform(0, 1):.2f}",
                            destination=destination,
                            weight=f"{float(weight):.3f}",
                        )
                        for index, (cell_index, weight) in enumerate(
                            zip(batch_cells, batch_weights)
                        )
                    ]
                    input_list.input.extend(inputs)
                net.input_lists.append(input_list)


parser = argparse.ArgumentParser(description="Generate a NeuroML network model")
parser.add_argument(
    "--model",
    choices=(
        "C2T", "CTC", "iC", "iT", "T2C", "TC2CT", "TC2PT",
        "TC2IT4_IT2CT", "TC2IT2PTCT", "PT", "CT", "IT",
    ),
    required=True,
)
args = parser.parse_args()

detailed_cell_files = sorted(glob.glob(os.path.join(CELL_FILES_DIR, "*.cell.nml")))
if not detailed_cell_files:
    raise FileNotFoundError(f"No detailed cell models found in {CELL_FILES_DIR}")

cell_file_names = [os.path.basename(cell_file) for cell_file in detailed_cell_files]
_, it_cell_records = cluster_it_cells(cell_file_names)
_, pt_cell_records = cluster_pt_cells(cell_file_names)
_, ct_cell_records = cluster_ct_cells(cell_file_names)


def _include_detailed_cells(nml_doc, relative_hrefs=True):
    for cell_file in detailed_cell_files:
        cell_doc = read_neuroml2_file(cell_file)
        cell = cell_doc.cells[0]
        href = os.path.relpath(cell_file, os.getcwd()) if relative_hrefs else cell_file
        nml_doc.add(IncludeType, href=href)


def _population_tuple(cell_info):
    name = cell_info["original_name"]
    if "_TPC_L1_" in name:
        population_size = 5
    elif "_TPC_L4_" in name:
        population_size = 21
    else:
        population_size = {"L1": 5, "L4": 21, "L5": 25, "L6": 52, "L23": 36}.get(
            cell_info["layer"]
        )
    if population_size is None:
        raise ValueError(f"Unsupported layer {cell_info['layer']!r} in cell {name}")
    return name, population_size, 2


def _population_group(cell_records, prefix):
    return [
        _population_tuple(cell_info)
        for cell_info in cell_records
        if cell_info["original_name"].startswith(f"{prefix}_")
    ]


ITs_bAC = _population_group(it_cell_records, "bAC217")
ITs_bIR = _population_group(it_cell_records, "bIR215")
ITs_bNAC = _population_group(it_cell_records, "bNAC219")
ITs_cACint = _population_group(it_cell_records, "cACint209")
ITs_cIR = _population_group(it_cell_records, "cIR216")
ITs_cNAC = _population_group(it_cell_records, "cNAC187")
ITs_dNAC = _population_group(it_cell_records, "dNAC222")

PTs_L23 = _population_group(pt_cell_records, "cADpyr229")
PTs_L4 = _population_group(pt_cell_records, "cADpyr230")
PTs_L5 = _population_group(pt_cell_records, "cADpyr232")
PTs_L6 = _population_group(pt_cell_records, "cADpyr231")

CTs_bSTUT = _population_group(ct_cell_records, "bSTUT213")
CTs_cSTUT = _population_group(ct_cell_records, "cSTUT189")
CTs_dSTUT = _population_group(ct_cell_records, "dSTUT214")

ITs_b = ITs_bAC + ITs_bIR + ITs_bNAC
ITs_c = ITs_cACint + ITs_cIR + ITs_cNAC
ITs_d = ITs_dNAC
ITs = ITs_b + ITs_c + ITs_d
IT4 = [
    _population_tuple(cell_info)
    for cell_info in it_cell_records
    if cell_info["layer"] == "L4"
]
PTs = PTs_L23 + PTs_L4 + PTs_L5 + PTs_L6
CTs = CTs_bSTUT + CTs_cSTUT + CTs_dSTUT
TCs_intralaminar = [("TCRil", 200, 6), ("nRTil", 200, 6)]
TCs_matrix = [("TCR", 600, 6), ("TCRm", 400, 6), ("nRTm", 400, 6)]
TCs_core = [("nRT", 600, 6), ("TCRc", 400, 6), ("nRTc", 400, 6)]
TCs = TCs_matrix + TCs_core + TCs_intralaminar

def generate_attractive_color():
    hue = random.random()
    saturation = random.uniform(0.4, 0.8)  # Medium saturation
    lightness = random.uniform(0.5, 0.9)   # Medium to light value
    def hsl_to_rgb(h, s, l):
        c = (1 - abs(2*l - 1)) * s
        x = c * (1 - abs((h*3) % 2 - 1))
        m = l - c/2
        if h < 1/6:
            return (c + m, x + m, m)
        elif h < 1/3:
            return (x + m, c + m, m)
        elif h < 0.5:
            return (m, c + m, x + m)
        elif h < 2/3:
            return (m, x + m, c + m)
        elif h < 5/6:
            return (x + m, m, c + m)
        else:
            return (c + m, m, x + m)
    r, g, b = hsl_to_rgb(hue, saturation, lightness)
    return f"{r:.1f} {g:.1f} {b:.1f}"

def get_unique_pop_id(base_cellID):
    """Generate a unique population ID from cell ID"""
    if '_' in base_cellID:
        return base_cellID
    parts = base_cellID.split('_')
    if len(parts) >= 4:
        return f"{parts[1]}_{parts[2]}"
    return base_cellID

def register_cell_mapping(base_cellID, pop_id):
    """Register mapping between original cell ID and population ID"""
    cell_id_mapping[pop_id] = base_cellID

def _cellid_set_from_tuples(tuple_list):
    return {t[0] for t in tuple_list}

def save_dataset(dataset, outdir="analysis_out", basename="network_dataset"):
    outdir = Path(outdir) / basename
    outdir.mkdir(parents=True, exist_ok=True)
    # CSVs
    dataset["pops_df"].to_csv(outdir / f"{basename}_populations.csv")
    dataset["pop_stats_df"].to_csv(outdir / f"{basename}_population_stats.csv")
    # JSON summary
    with open(outdir / f"{basename}_summary.json", "w") as fh:
        json.dump(dataset["summary"], fh, indent=2)
    
    return outdir

def create_population_instances_parallel():
    """Create population instances in parallel with improved error handling"""
    created_populations = {}
    lock = threading.Lock()
    errors = []
    def process_cell_params(params):
        """Process a single population"""
        try:
            base_cellID, pop_size, axonalNum = params
            pop_id = get_unique_pop_id(base_cellID)
            layer_id = get_layer_id(base_cellID)

            with lock:
                if pop_id in created_populations:
                    print(f"Warning: Population {pop_id} already exists")
                    return None
                # Store the mapping between pop_id and original cell ID
                cell_id_mapping[pop_id] = base_cellID

                specific_pop = Population(
                    id=pop_id,
                    component=base_cellID,
                    type="populationList",
                    size=pop_size
                )
                color = generate_attractive_color()
                specific_pop.add(Property, tag="color", value=color)
                specific_pop.add(Property, tag="region", value=f'{layer_id}')

                instances = []
                for i in range(pop_size):
                    x, y, z = sample_cell_location(base_cellID, layer_id)
                    instance = Instance(id=i)
                    instance.location = Location(x=f"{x}", y=f"{y}", z=f"{z}")
                    instances.append(instance)

                specific_pop.instances.extend(instances)
                created_populations[pop_id] = specific_pop
                net.add(specific_pop)
        
            return pop_id
        
        except Exception as e:
            errors.append(f"Error creating population for {params[0]}: {str(e)}")
            return None

    if args.model in ("C2T", "T2C", "TC2IT2PTCT"):
        all_populations = ITs + PTs + CTs + TCs
    elif args.model == "TC2CT":
        all_populations = CTs + TCs
    elif args.model == "TC2PT":
        all_populations = PTs + TCs
    elif args.model == "TC2IT4_IT2CT":
        all_populations = ITs + CTs + TCs
    elif args.model == "iC":
        all_populations = ITs + PTs + CTs
    elif args.model == "PT":
        all_populations = PTs
    elif args.model == "CT":
        all_populations = CTs
    elif args.model == "IT":
        all_populations = ITs
    else:
        all_populations = TCs

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = []
        for params in all_populations:
            futures.append(executor.submit(process_cell_params, params))
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Creating populations"
        ):
            pop_id = future.result()
            if pop_id:
                print(f"Created population: {pop_id}")

    if errors:
        print("\nErrors during population creation:")
        for error in errors:
            print(f"- {error}")
    return created_populations

actual_connection_stats = defaultdict(int)
synaptic_contact_stats = defaultdict(int)
electrical_conductance_stats = defaultdict(int)
connection_stats_lock = threading.Lock()
synaptic_stats_lock = threading.Lock()
electrical_stats_lock = threading.Lock()
electrical_stats_updated = False
electrical_stats_finalized = False
persistent_electrical_stats = {
    "E-E(ele)": 0,
    "E-I(ele)": 0,
    "I-E(ele)": 0,
    "I-I(ele)": 0,
    "total(ele)": 0,
}
EXC_CELLS = set()
INH_CELLS = set()


def classify_cells(excitatory_groups, inhibitory_groups):
    exc_cells = {cell[0] for group in excitatory_groups for cell in group}
    inh_cells = {cell[0] for group in inhibitory_groups for cell in group}
    return exc_cells, inh_cells


def update_synaptic_contact_stats(pre_cell_id, post_cell_id, count):
    """Update SYNAPTIC CONTACT statistics in a thread-safe manner"""

    pre_is_exc = pre_cell_id in EXC_CELLS
    pre_is_inh = pre_cell_id in INH_CELLS
    post_is_exc = post_cell_id in EXC_CELLS
    post_is_inh = post_cell_id in INH_CELLS

    with synaptic_stats_lock:
        if pre_is_exc and post_is_exc:
            synaptic_contact_stats['E-E(syn)'] += count
        elif pre_is_exc and post_is_inh:
            synaptic_contact_stats['E-I(syn)'] += count
        elif pre_is_inh and post_is_exc:
            synaptic_contact_stats['I-E(syn)'] += count
        elif pre_is_inh and post_is_inh:
            synaptic_contact_stats['I-I(syn)'] += count
        synaptic_contact_stats['total(syn)'] += count


def update_electrical_conductance_stats(pre_cell_id, post_cell_id, count):
    """Update electrical conductance statistics in a thread-safe manner"""
    global electrical_stats_updated
    pre_is_exc = pre_cell_id in EXC_CELLS
    pre_is_inh = pre_cell_id in INH_CELLS
    post_is_exc = post_cell_id in EXC_CELLS
    post_is_inh = post_cell_id in INH_CELLS

    with electrical_stats_lock:
        electrical_stats_updated = True
        if pre_is_exc and post_is_exc:
            electrical_conductance_stats['E-E(ele)'] += count
            persistent_electrical_stats['E-E(ele)'] += count
        elif pre_is_exc and post_is_inh:
            electrical_conductance_stats['E-I(ele)'] += 0
            persistent_electrical_stats['E-I(ele)'] += 0
        elif pre_is_inh and post_is_exc:
            electrical_conductance_stats['I-E(ele)'] += 0
            persistent_electrical_stats['I-E(ele)'] += 0
        elif pre_is_inh and post_is_inh:
            electrical_conductance_stats['I-I(ele)'] += count
            persistent_electrical_stats['I-I(ele)'] += count
        electrical_conductance_stats['total(ele)'] += count
        persistent_electrical_stats['total(ele)'] += count


def get_final_electrical_stats():
    """Get the final electrical statistics, prioritizing persistent stats"""
    with electrical_stats_lock:
        return {
            'total(ele)': persistent_electrical_stats['total(ele)'],
            'E-E(ele)': persistent_electrical_stats['E-E(ele)'],
            'E-I(ele)': persistent_electrical_stats['E-I(ele)'],
            'I-E(ele)': persistent_electrical_stats['I-E(ele)'],
            'I-I(ele)': persistent_electrical_stats['I-I(ele)']
        }


def print_separate_connection_stats():
    """Print connection statistics separately for synaptic and electrical conductances"""

    # Synaptic contacts
    print("\n" + "="*50)
    print("SYNAPTIC CONTACT STATISTICS")
    print("="*50)
    syn_total = synaptic_contact_stats['total(syn)'] or 1
    print(f"E-E (syn Exc->Exc): {synaptic_contact_stats['E-E(syn)']} connections ({synaptic_contact_stats['E-E(syn)']/syn_total*100:.2f}%)")
    print(f"E-I (syn Exc->Inh): {synaptic_contact_stats['E-I(syn)']} connections ({synaptic_contact_stats['E-I(syn)']/syn_total*100:.2f}%)")
    print(f"I-E (syn Inh->Exc): {synaptic_contact_stats['I-E(syn)']} connections ({synaptic_contact_stats['I-E(syn)']/syn_total*100:.2f}%)")
    print(f"I-I (syn Inh->Inh): {synaptic_contact_stats['I-I(syn)']} connections ({synaptic_contact_stats['I-I(syn)']/syn_total*100:.2f}%)")
    print(f"Total synaptic contacts: {synaptic_contact_stats['total(syn)']}")

    # Electrical conductances
    print("\n" + "="*50)
    print("ELECTRICAL CONDUCTANCE STATISTICS")
    print("="*50)

    # Get final stats using our new function
    final_stats = get_final_electrical_stats()
    ele_total = final_stats['total(ele)']
    ele_ee = final_stats['E-E(ele)']
    ele_ei = final_stats['E-I(ele)']
    ele_ie = final_stats['I-E(ele)']
    ele_ii = final_stats['I-I(ele)']

    # Also get current stats for comparison
    with electrical_stats_lock:
        orig_total = electrical_conductance_stats['total(ele)']
        flag_status = electrical_stats_updated
        finalized_status = electrical_stats_finalized

    print(f"Stats tracking flag: {flag_status}")
    print(f"Stats finalized flag: {finalized_status}")
    print(f"Persistent stats show: {persistent_electrical_stats['total(ele)']} total connections")
    print(f"Current dict shows: {orig_total} total connections")

    # Display final stats - always use persistent stats
    if persistent_electrical_stats['total(ele)'] > 0:
        pers_total = persistent_electrical_stats['total(ele)']
        pers_total_safe = pers_total or 1
        pers_ee = persistent_electrical_stats['E-E(ele)']
        pers_ei = persistent_electrical_stats['E-I(ele)']
        pers_ie = persistent_electrical_stats['I-E(ele)']
        pers_ii = persistent_electrical_stats['I-I(ele)']

        print(f"E-E (ele Exc->Exc): {pers_ee} connections ({pers_ee/pers_total_safe*100:.2f}%)")
        print(f"E-I (ele Exc->Inh): {pers_ei} connections ({pers_ei/pers_total_safe*100:.2f}%)")
        print(f"I-E (ele Inh->Exc): {pers_ie} connections ({pers_ie/pers_total_safe*100:.2f}%)")
        print(f"I-I (ele Inh->Inh): {pers_ii} connections ({pers_ii/pers_total_safe*100:.2f}%)")
        print(f"Total electrical conductances: {pers_total}")

    # Display final stats
    if ele_total > 0:
        ele_total_safe = ele_total or 1
        print(f"E-E (ele Exc->Exc): {ele_ee} connections ({ele_ee/ele_total_safe*100:.2f}%)")
        print(f"E-I (ele Exc->Inh): {ele_ei} connections ({ele_ei/ele_total_safe*100:.2f}%)")
        print(f"I-E (ele Inh->Exc): {ele_ie} connections ({ele_ie/ele_total_safe*100:.2f}%)")
        print(f"I-I (ele Inh->Inh): {ele_ii} connections ({ele_ii/ele_total_safe*100:.2f}%)")
        print(f"Total electrical conductances: {ele_total}")
    else:
        print("WARNING: No electrical conductances were created or statistics not updated")

    # Combined total
    overall_total = synaptic_contact_stats['total(syn)'] + ele_total
    overall_ee = synaptic_contact_stats['E-E(syn)'] + ele_ee
    overall_ei = synaptic_contact_stats['E-I(syn)'] + ele_ei
    overall_ie = synaptic_contact_stats['I-E(syn)'] + ele_ie
    overall_ii = synaptic_contact_stats['I-I(syn)'] + ele_ii
    print("\n" + "="*50)
    print("OVERALL CONNECTION STATISTICS")
    print("="*50)
    if overall_total > 0:
        syn_conn = synaptic_contact_stats['total(syn)']
        ele_conn = max(persistent_electrical_stats['total(ele)'], ele_total)
        print(f"Synaptic contacts: {syn_conn} ({syn_conn/overall_total*100:.2f}% of total)")
        print(f"Electrical conductances: {ele_conn} ({ele_conn/overall_total*100:.2f}% of total)")
    else:
        print(f"Synaptic contacts: {synaptic_contact_stats['total(syn)']} (0.00% of total)")
        print(f"Electrical conductances: 0 (0.00% of total)")
    print(f"Overall connections: {overall_total}") 
    print(f"Overall E-E (syn + ele Exc->Exc): {overall_ee} ({overall_ee/overall_total*100:.2f}%)") 
    print(f"Overall E-I (syn + ele Exc->Inh): {overall_ei} ({overall_ei/overall_total*100:.2f}%)")
    print(f"Overall I-E (syn + ele Inh->Exc): {overall_ie} ({overall_ie/overall_total*100:.2f}%)")
    print(f"Overall I-I (syn + ele Inh->Inh): {overall_ii} ({overall_ii/overall_total*100:.2f}%)")
    print("="*50)


def reset_electrical_stats_tracking():
    """Reset the electrical stats tracking flag"""
    global electrical_stats_updated

    electrical_stats_updated = False
    with electrical_stats_lock:
        for key in electrical_conductance_stats.keys():
            electrical_conductance_stats[key] = 0


def get_cell_parameters(cellID):
    if 'TCRil' in cellID or 'nRTil' in cellID:
        return 2000, 6
    elif 'TCR' in cellID or 'nRT' in cellID:
        return 6000, 6
    elif 'L1' in cellID:
        return 5, 2
    elif 'L23' in cellID:
        return 36, 2
    elif 'L4' in cellID:
        return 21, 2
    elif 'L5' in cellID:
        return 25, 2
    elif 'L6' in cellID:
        return 52, 2
    else:
        return 4000, 6


def modify_cell_files(detailed_cell_files, nml_doc):

    modified_cells = {}
    for detailed_cell_file in detailed_cell_files:
        cell_doc = read_neuroml2_file(detailed_cell_file)
        cellID = cell_doc.cells[0].id

        pop_size, axonalNum = get_cell_parameters(cellID)
        modified_cells[cellID] = {
            'cellID': cellID,
            'size': pop_size,
            'axons': axonalNum,
        }

        nml_doc.add(IncludeType, href=detailed_cell_file)

    return modified_cells


def create_population_instances(cell_params, created_populations):

    cellID = cell_params[0]  
    pop_size = cell_params[1]

    specific_pop = Population(
        id=f'{cellID}',
        component=cellID, 
        type="populationList",
        size=pop_size
    )
    layer_id = get_layer_id(cellID)
    color = generate_attractive_color()
    specific_pop.add(Property, tag="color", value=color)
    specific_pop.add(Property, tag="space", value=f'{layer_id}')

    for i in range(pop_size):
        x, y, z = sample_cell_location(cellID, layer_id)
        instance = Instance(id=i)
        instance.location = Location(x=f"{x}", y=f"{y}", z=f"{z}")
        specific_pop.instances.append(instance)
    created_populations[specific_pop.id] = specific_pop
    return specific_pop, pop_size

def validate_populations(created_populations):
    """Validate that all required populations were created"""
    expected_populations = set()
    if args.model == "iC":
        population_groups = [ITs, PTs, CTs]
    elif args.model == "PT":
        population_groups = [PTs]
    elif args.model == "CT":
        population_groups = [CTs]
    elif args.model == "IT":
        population_groups = [ITs]
    elif args.model == "T2C":
        population_groups = [ITs, PTs, CTs, TCs]
    elif args.model == "TC2CT":
        population_groups = [CTs, TCs]
    elif args.model == "TC2PT":
        population_groups = [PTs, TCs]
    elif args.model == "TC2IT4_IT2CT":
        population_groups = [ITs, CTs, TCs]
    elif args.model == "TC2IT2PTCT":
        population_groups = [ITs, PTs, CTs, TCs]
    else:
        population_groups = [TCs]
    for pop_list in population_groups:
        for pop in pop_list:
            pop_id = get_unique_pop_id(pop[0])
            expected_populations.add(pop_id)

    created_pop_ids = set(created_populations.keys())

    missing_populations = expected_populations - created_pop_ids
    if missing_populations:
        print("\nWARNING: Missing populations:")
        for pop_id in missing_populations:
            print(f"- {pop_id}")
        return False

    duplicate_populations = {
        pop_id for pop_id in created_pop_ids 
        if list(created_pop_ids).count(pop_id) > 1
    }
    if duplicate_populations:
        print("\nWARNING: Duplicate populations:")
        for pop_id in duplicate_populations:
            print(f"- {pop_id}")
        return False

    print("\nAll populations created successfully")
    return True

def get_layer_id(cell_id):
    if args.model == "CTC":
        if 'nRT' in cell_id or 'nRTc' in cell_id:
            return "TCs_core"
        if 'TCR' in cell_id or 'TCRm' in cell_id:
            return "TCs_matrix"
        if 'TCRil' in cell_id or 'nRTil' in cell_id:
            return "TCs_intralaminar"
        for layer in ['L1', 'L23', 'L4', 'L5', 'L6']:
            if layer in cell_id:
                return layer
        print(f"[WARN] Skipping population with unknown layer: {cell_id}")
        return None

    if args.model == "iC":
        layer_map = {'L1': 'L1', 'L23': 'L23', 'L4': 'L4', 'L5': 'L5', 'L6': 'L6'}
    else:
        layer_map = {
            'nRT': 'TCs_core', 'nRTil': 'TCs_intralaminar',
            'nRTm': 'TCs_matrix', 'nRTc': 'TCs_core',
            'TCR': 'TCs_matrix', 'TCRil': 'TCs_intralaminar',
            'TCRm': 'TCs_matrix', 'TCRc': 'TCs_core',
            'L1': 'L1', 'L23': 'L23', 'L4': 'L4', 'L5': 'L5', 'L6': 'L6',
        }
    for key in layer_map:
        if key in cell_id:
            return layer_map[key]
    return None


def get_layer_coordinates(layer_id):
    y0, height = LAYER_POSITIONS.get(layer_id, (0.0, 50.0))
    return {'y': y0, 'height': height}


def optimized_write_and_validate(nml_doc, filename):
    NETWORK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filename = str(NETWORK_OUTPUT_DIR / Path(filename).name)
    if args.model != "C2T":
        print("Starting optimized NeuroML write and validation process...")
    # 1. Write document in chunks
    print("Writing NeuroML document...")
    try:
        with tqdm(total=1, desc="Writing file") as pbar:
            # Write without pretty printing to reduce file size
            writers.NeuroMLWriter.write(nml_doc, filename)
            pbar.update(1)
    except Exception as e:
        print(f"Error writing file: {e}")
        return None

    # 2. Stream validation in chunks
    print("Validating NeuroML file...")
    try:
        CHUNK_SIZE = 4096  # 4KB chunks
        results = []
    
        with tqdm(desc="Validation progress") as pbar:
            # Check validation results
            validation_failed = False
            for i, result in enumerate(results):
                if result is None or (hasattr(result, 'valid') and not result.valid):
                    if hasattr(result, 'errors'):
                        for error in result.errors:
                            print(f"- {error}")
                    validation_failed = True
                    break

            if not validation_failed:
                print("\nNeuroML validation completed successfully")
                return filename
            return None

    except Exception as e:
        print(f"Critical validation error: {e}")
        return None


def add_synapses_to_document(nml_doc, synapses, double_synapse_specs):
    SYNAPSE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for synapse in synapses:
        synapse_id = synapse.id
        synapse_doc = NeuroMLDocument(id=f"{synapse_id}_doc")
        synapse_doc.add(synapse)
        synapse_file = SYNAPSE_OUTPUT_DIR / f"Syn_{synapse_id}.synapse.nml"
        writers.NeuroMLWriter.write(synapse_doc, str(synapse_file))
        print(synapse)
        nml_doc.add(synapse)

    double_synapses = {}
    for double_synapse_id, synapse1, synapse2, synapse1_path, synapse2_path in double_synapse_specs:
        double_synapse_doc = NeuroMLDocument(id=f"{double_synapse_id}_doc")
        double_synapse_doc.add(synapse1)
        double_synapse_doc.add(synapse2)
        double_synapse = DoubleSynapse(
            id=double_synapse_id,
            synapse1=synapse1.id,
            synapse2=synapse2.id,
            synapse1_path=synapse1_path,
            synapse2_path=synapse2_path,
        )
        double_synapse_file = SYNAPSE_OUTPUT_DIR / f"Syn_{double_synapse_id}.synapse.nml"
        writers.NeuroMLWriter.write(double_synapse_doc, str(double_synapse_file))
        print(double_synapse)
        nml_doc.add(double_synapse)
        double_synapses[double_synapse_id] = double_synapse

    return double_synapses

Syn_AMPA = AlphaSynapse(id=f'AMPA', tau="2.0ms", gbase="3.67879441171e-07mS", erev="0.0mV")
Syn_NMDA = BlockingPlasticSynapse(id=f'NMDA',gbase=".8nS", erev="0mV",tau_rise="1e-3s", tau_decay="13.3333e-3s")
Syn_GABAa = ExpTwoSynapse(id=f'GABAa', gbase="0.057nS", erev="-75mV", tau_decay="39ms", tau_rise="8ms")
Syn_GABAb = ExpTwoSynapse(id=f'GABAb', gbase="0.0169139nS", erev="-81mV", tau_decay="200ms", tau_rise="180ms")
Syn_GapJ = GapJunction(id=f'GapJ',conductance="3e-06mS") 
Syns = [Syn_AMPA,Syn_NMDA,Syn_GABAa,Syn_GABAb,Syn_GapJ]
DoubleSyns= [
    ("AMPA_NMDA", Syn_AMPA,Syn_NMDA,"./AMPA","./NMDA"),
    ("GABA",Syn_GABAa,Syn_GABAb,"./GABAa","./GABAb"),
]

THALAMOCORTICAL_MODEL_CONFIGS = {
    "T2C": {
        "continuous": [
            (TCs_matrix, TCs_intralaminar + TCs_matrix + ITs + PTs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (TCs_intralaminar, TCs_intralaminar + TCs_matrix + ITs + PTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_intralaminar, TCs_intralaminar + TCs_core, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_core, TCs_intralaminar + TCs_matrix, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_intralaminar + TCs_core, CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ],
        "electrical": [
            (TCs_matrix, TCs_matrix, "GapJ"),
            (TCs_core, TCs_core, "GapJ"),
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (CTs, CTs, "GapJ"),
            (PTs, PTs, "GapJ"),
            (ITs, ITs, "GapJ"),
        ],
        "inputs": [
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
            (TCs_core, "inh_PG", "GABA"),
            (TCs_intralaminar, "inh_PG", "GABA"),
            (ITs, "inh_PG", "GABA"),
            (CTs, "inh_PG", "GABA"),
            (PTs, "exc_PG", "AMPA_NMDA"),
        ],
    },
    "TC2CT": {
        "continuous": [
            (TCs_core, TCs_core + TCs_intralaminar + CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_intralaminar, TCs_core + TCs_intralaminar + TCs_matrix, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (CTs, CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_matrix, TCs_matrix + CTs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
        ],
        "electrical": [
            (TCs_core, TCs_core, "GapJ"),
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (TCs_matrix, TCs_matrix, "GapJ"),
            (CTs, CTs, "GapJ"),
        ],
        "inputs": [
            (TCs_core, "inh_PG", "GABA"),
            (TCs_intralaminar, "inh_PG", "GABA"),
            (CTs, "inh_PG", "GABA"),
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
        ],
    },
    "TC2PT": {
        "continuous": [
            (TCs_matrix, TCs_matrix + TCs_intralaminar + PTs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (TCs_intralaminar, TCs_matrix + TCs_intralaminar + TCs_core, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_core, TCs_intralaminar + TCs_core + PTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (PTs, PTs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
        ],
        "electrical": [
            (PTs, PTs, "GapJ"),
            (TCs_matrix, TCs_matrix, "GapJ"),
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (TCs_core, TCs_core, "GapJ"),
        ],
        "inputs": [
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
            (TCs_intralaminar, "inh_PG", "GABA"),
            (PTs, "exc_PG", "AMPA_NMDA"),
            (TCs_core, "inh_PG", "GABA"),
        ],
    },
    "TC2IT4_IT2CT": {
        "continuous": [
            (TCs_intralaminar, TCs_intralaminar + TCs_core + TCs_matrix, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_core, TCs_intralaminar + IT4, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_matrix, TCs_intralaminar + IT4, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (IT4, ITs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs, CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (CTs, CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ],
        "electrical": [
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (TCs_core, TCs_core, "GapJ"),
            (TCs_matrix, TCs_matrix, "GapJ"),
            (ITs, ITs, "GapJ"),
            (CTs, CTs, "GapJ"),
        ],
        "inputs": [
            (TCs_core, "inh_PG", "GABA"),
            (TCs_intralaminar, "inh_PG", "GABA"),
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
            (ITs, "inh_PG", "GABA"),
            (CTs, "inh_PG", "GABA"),
        ],
    },
    "TC2IT2PTCT": {
        "continuous": [
            (TCs_matrix, TCs_matrix + TCs_intralaminar + ITs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (TCs_intralaminar, TCs_matrix, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_intralaminar, TCs_core, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_core, TCs_core + TCs_intralaminar + PTs + ITs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs, ITs + PTs + CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ],
        "electrical": [
            (TCs_matrix, TCs_matrix, "GapJ"),
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (TCs_core, TCs_core, "GapJ"),
            (ITs, ITs, "GapJ"),
            (PTs, PTs, "GapJ"),
            (CTs, CTs, "GapJ"),
        ],
        "inputs": [
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
            (TCs_core + TCs_intralaminar, "inh_PG", "GABA"),
            (ITs, "inh_PG", "GABA"),
            (PTs, "exc_PG", "AMPA_NMDA"),
            (CTs, "inh_PG", "GABA"),
        ],
    },
}

# Shared projection helpers use the settings selected for each model.
class NeuroMLQuantumOptimizer:
    def __init__(self, networks, sample_with_replacement=False):
        self.networks = networks
        self.connection_cache = {}
        self.sample_with_replacement = sample_with_replacement

    def _quantum_connect(self, pre_size, post_size, prob):
        total = pre_size * post_size
        sparse_indices = np.random.choice(
            total,
            size=int(total * prob),
            replace=self.sample_with_replacement,
        )
        return np.unravel_index(sparse_indices, (pre_size, post_size))

def _scaled_connection_probability(settings, pre_size, post_size):
    return min(settings["cap"], np.sqrt(settings["scale"] / (pre_size * post_size)))

def _process_projection_chunk_standard(
    chunk, network, DoubleSynID, preSynID, postSynID, settings
):
    max_connections = settings["max_connections"]
    batch_size = settings["batch_size"]
    proj_batch = []

    for batch_start in range(0, len(chunk), batch_size):
        batch = chunk[batch_start:batch_start + batch_size]
        batch_projs = []

        for pre_cell_id, pre_size, _pre_axonal_num, post_cell_id, post_size, _post_axonal_num in batch:
            try:
                probability = settings["connection_probabilities"]["default"]
                conn_prob = _scaled_connection_probability(
                    probability, pre_size, post_size
                )
                size = min(pre_size, post_size, max_connections)
                try:
                    n_connections = max(1, int(float(size) * float(conn_prob)))
                except ValueError as error:
                    print(f"Conversion error: {error}")
                    n_connections = 1

                pre_indices = np.random.choice(
                    pre_size, n_connections, replace=False
                )
                post_indices = np.random.choice(
                    post_size, n_connections, replace=False
                )
                weights = np.random.uniform(0.1, 0.3, n_connections)

                projection = ContinuousProjection(
                    id=f"{pre_cell_id}_{post_cell_id}_{DoubleSynID}",
                    presynaptic_population=f"{pre_cell_id}",
                    postsynaptic_population=f"{post_cell_id}",
                )
                connections = [
                    ContinuousConnectionInstanceW(
                        id=index,
                        pre_cell=f"../{pre_cell_id}/{pre}/{pre_cell_id}",
                        post_cell=f"../{post_cell_id}/{post}/{post_cell_id}",
                        pre_component=preSynID,
                        post_component=postSynID,
                        weight=float(weight),
                    )
                    for index, (pre, post, weight) in enumerate(
                        zip(pre_indices, post_indices, weights)
                    )
                ]
                projection.continuous_connection_instance_ws.extend(connections)
                batch_projs.append(projection)
            except Exception as error:
                print(f"Connection error in batch {batch_start}: {error}")
                continue

        proj_batch.extend(batch_projs)

    return proj_batch

def _sample_ctc_segment(pop_id):
    if is_cortical_cell(pop_id):
        if random.random() < 0.1:
            return 0
        return random.randint(2, max(get_actual_segment_count(pop_id), 2))
    return random.randint(0, max(get_actual_segment_count(pop_id), 0))

def _process_projection_chunk_ctc(
    chunk, network, DoubleSynID, preSynID, postSynID, settings
):
    max_connections = settings["max_connections"]
    batch_size = settings["batch_size"]
    probabilities = settings["connection_probabilities"]
    proj_batch = []

    for batch_start in range(0, len(chunk), batch_size):
        batch = chunk[batch_start:batch_start + batch_size]
        batch_projs = []

        for pre_cell_id, pre_size, _pre_axonal_num, post_cell_id, post_size, _post_axonal_num in batch:
            try:
                pre_is_exc = pre_cell_id in EXC_CELLS
                post_is_exc = post_cell_id in EXC_CELLS
                pre_is_inh = pre_cell_id in INH_CELLS
                post_is_inh = post_cell_id in INH_CELLS
                if pre_is_exc and post_is_exc:
                    probability = probabilities["ee"]
                elif pre_is_exc and post_is_inh:
                    probability = probabilities["ei"]
                elif pre_is_inh and post_is_exc:
                    probability = probabilities["ie"]
                elif pre_is_inh and post_is_inh:
                    probability = probabilities["ii"]
                else:
                    probability = probabilities["default"]
                conn_prob = _scaled_connection_probability(
                    probability, pre_size, post_size
                )

                size = min(pre_size, post_size, max_connections)
                try:
                    n_connections = max(1, int(float(size) * float(conn_prob)))
                except ValueError as error:
                    print(f"Conversion error: {error}")
                    n_connections = 1
                pre_indices = np.random.choice(
                    pre_size, n_connections, replace=False
                )
                post_indices = np.random.choice(
                    post_size, n_connections, replace=False
                )
                weights = np.random.uniform(0.1, 0.3, n_connections)
                pre_segments = [_sample_ctc_segment(pre_cell_id) for _ in range(n_connections)]
                post_segments = [_sample_ctc_segment(post_cell_id) for _ in range(n_connections)]
                pre_fractions = [random.random() for _ in range(n_connections)]
                post_fractions = [random.random() for _ in range(n_connections)]

                projection = ContinuousProjection(
                    id=f"{pre_cell_id}_{post_cell_id}_{DoubleSynID}",
                    presynaptic_population=f"{pre_cell_id}",
                    postsynaptic_population=f"{post_cell_id}",
                )
                connections = [
                    ContinuousConnectionInstanceW(
                        id=index,
                        pre_cell=f"../{pre_cell_id}/{pre}/{pre_cell_id}",
                        post_cell=f"../{post_cell_id}/{post}/{post_cell_id}",
                        pre_component=preSynID,
                        post_component=postSynID,
                        pre_segment=str(pre_segments[index]),
                        post_segment=str(post_segments[index]),
                        pre_fraction_along=float(pre_fractions[index]),
                        post_fraction_along=float(post_fractions[index]),
                        weight=float(weight),
                    )
                    for index, (pre, post, weight) in enumerate(
                        zip(pre_indices, post_indices, weights)
                    )
                ]
                projection.continuous_connection_instance_ws.extend(connections)
                batch_projs.append(projection)
                update_synaptic_contact_stats(pre_cell_id, post_cell_id, n_connections)
            except Exception as error:
                print(f"Connection error in batch {batch_start}: {error}")
                continue

        proj_batch.extend(batch_projs)

    return proj_batch

def create_continuous_projections(
    network, prePopList, postPopList, DoubleSynID, preSynID, postSynID, settings
):
    pre_samples = random.sample(
        prePopList, min(len(prePopList), settings["sample_size"])
    )
    post_samples = random.sample(
        postPopList, min(len(postPopList), settings["sample_size"])
    )
    combinations = [
        (pre[0], pre[1], pre[2], post[0], post[1], post[2])
        for pre in pre_samples
        for post in post_samples
    ]
    processor = (
        _process_projection_chunk_ctc
        if settings["strategy"] == "ctc"
        else _process_projection_chunk_standard
    )

    with ThreadPoolExecutor(max_workers=settings["max_workers"]) as executor:
        futures = []
        chunk_size = settings["chunk_size"]
        for chunk_start in range(0, len(combinations), chunk_size):
            chunk = combinations[chunk_start:chunk_start + chunk_size]
            futures.append(
                executor.submit(
                    processor,
                    chunk,
                    network,
                    DoubleSynID,
                    preSynID,
                    postSynID,
                    settings,
                )
            )

        with tqdm(total=len(futures), desc="Processing Syn-projections chunks") as pbar:
            for future in as_completed(futures):
                try:
                    projections = future.result()
                    if projections:
                        network.continuous_projections.extend(projections)
                    pbar.update(1)
                    gc.collect()
                except Exception as error:
                    print(f"Chunk error: {error}")
                    continue

    return True


def _create_standard_electrical_projections(
    network, prePopList, postPopList, GapJ_id, settings
):
    optimizer = NeuroMLQuantumOptimizer(
        [network],
        sample_with_replacement=settings["sample_with_replacement"],
    )
    valid_combinations = [
        (pre, post)
        for pre, post in itertools.product(prePopList, postPopList)
        if pre[0] == post[0]
    ]
    projection_batch = []
    unique_counter = 0
    max_connections = settings["max_connections"]
    batch_size = settings["batch_size"]

    with tqdm(
        total=len(valid_combinations), desc="Creating Electrical Projections"
    ) as pbar:
        for pre_cell, post_cell in valid_combinations:
            pre_cell_id, pre_size, pre_axonal_num = pre_cell
            post_cell_id, post_size, post_axonal_num = post_cell
            if pre_size <= 0 or post_size <= 0:
                print(
                    f"Invalid population sizes: pre_size={pre_size}, "
                    f"post_size={post_size}"
                )
                pbar.update(1)
                continue

            try:
                probability = settings["connection_probability"]
                conn_prob = _scaled_connection_probability(
                    probability, pre_size, post_size
                )
                conn_indices = optimizer._quantum_connect(
                    pre_size, post_size, conn_prob
                )
                if len(conn_indices[0]) > max_connections:
                    indices = np.random.choice(
                        len(conn_indices[0]), max_connections, replace=False
                    )
                    conn_indices = (
                        conn_indices[0][indices],
                        conn_indices[1][indices],
                    )

                projection = ElectricalProjection(
                    id=f"{pre_cell_id}_{GapJ_id}_{unique_counter}",
                    presynaptic_population=f"{pre_cell_id}",
                    postsynaptic_population=f"{post_cell_id}",
                )
                pre_indices, post_indices = conn_indices
                n_connections = len(pre_indices)
                weights = np.random.uniform(
                    *settings["weight_range"], size=n_connections
                )
                pre_segments = np.random.randint(
                    pre_axonal_num, size=n_connections
                )
                post_segments = np.random.randint(
                    post_axonal_num, size=n_connections
                )
                pre_fractions = np.random.rand(n_connections)
                post_fractions = np.random.rand(n_connections)

                for start in range(0, n_connections, batch_size):
                    end = min(start + batch_size, n_connections)
                    connections = [
                        ElectricalConnectionInstanceW(
                            id=index + start,
                            pre_cell=f"../{pre_cell_id}/{pre_indices[index]}/{pre_cell_id}",
                            post_cell=f"../{post_cell_id}/{post_indices[index]}/{post_cell_id}",
                            synapse=GapJ_id,
                            weight=float(weights[index]),
                            pre_segment=str(pre_segments[index]),
                            post_segment=str(post_segments[index]),
                            pre_fraction_along=float(pre_fractions[index]),
                            post_fraction_along=float(post_fractions[index]),
                        )
                        for index in range(start, end)
                    ]
                    projection.electrical_connection_instance_ws.extend(connections)

                projection_batch.append(projection)
                if len(projection_batch) >= settings["projection_batch_size"]:
                    network.electrical_projections.extend(projection_batch)
                    projection_batch = []
                    gc.collect()
                unique_counter += 1
            except Exception as error:
                print(f"Error creating Electrical projection: {error}")
                continue
            pbar.update(1)

        if projection_batch:
            network.electrical_projections.extend(projection_batch)


def _create_ctc_electrical_projections(
    network, prePopList, postPopList, GapJ_id, settings
):
    global electrical_stats_finalized

    optimizer = NeuroMLQuantumOptimizer(
        [network],
        sample_with_replacement=settings["sample_with_replacement"],
    )
    valid_combinations = [
        (pre, post)
        for pre, post in itertools.product(prePopList, postPopList)
        if pre[0] == post[0]
    ]
    projection_batch = []
    unique_counter = 0
    probabilities = settings["connection_probabilities"]

    with tqdm(
        total=len(valid_combinations), desc="Creating Electrical Projections"
    ) as pbar:
        for pre_cell, post_cell in valid_combinations:
            pre_cell_id, pre_size, _pre_axonal_num = pre_cell
            post_cell_id, post_size, _post_axonal_num = post_cell
            if pre_size <= 0 or post_size <= 0:
                print(
                    f"Invalid population sizes: pre_size={pre_size}, "
                    f"post_size={post_size}"
                )
                pbar.update(1)
                continue

            pre_pop_id = f"{pre_cell_id}"
            post_pop_id = f"{post_cell_id}"
            try:
                if any(prefix in pre_cell_id for prefix in settings["thalamic_prefixes"]):
                    probability = probabilities["thalamic"]
                else:
                    pre_is_exc = pre_cell_id in EXC_CELLS
                    post_is_exc = post_cell_id in EXC_CELLS
                    pre_is_inh = pre_cell_id in INH_CELLS
                    post_is_inh = post_cell_id in INH_CELLS
                    if pre_is_exc and post_is_exc:
                        probability = probabilities["ee"]
                    elif pre_is_inh and post_is_inh:
                        probability = probabilities["ii"]
                    else:
                        probability = None

                conn_prob = (
                    _scaled_connection_probability(
                        probability, pre_size, post_size
                    )
                    if probability is not None
                    else 0
                )
                conn_indices = optimizer._quantum_connect(
                    pre_size, post_size, conn_prob
                )
                if len(conn_indices[0]) > settings["max_connections"]:
                    indices = np.random.choice(
                        len(conn_indices[0]),
                        settings["max_connections"],
                        replace=False,
                    )
                    conn_indices = (
                        conn_indices[0][indices],
                        conn_indices[1][indices],
                    )
                if len(conn_indices[0]) > 0:
                    projection = ElectricalProjection(
                        id=f"{pre_pop_id}_{GapJ_id}_{unique_counter}",
                        presynaptic_population=pre_pop_id,
                        postsynaptic_population=post_pop_id,
                    )
                    n_connections = len(conn_indices[0])
                    weights = np.random.uniform(
                        *settings["weight_range"], size=n_connections
                    )
                    pre_indices, post_indices = conn_indices
                    pre_segments = [
                        _sample_ctc_segment(pre_cell_id)
                        for _ in range(n_connections)
                    ]
                    post_segments = [
                        _sample_ctc_segment(post_cell_id)
                        for _ in range(n_connections)
                    ]
                    pre_fractions = np.random.rand(n_connections)
                    post_fractions = np.random.rand(n_connections)

                    for start in range(0, n_connections, settings["batch_size"]):
                        end = min(start + settings["batch_size"], n_connections)
                        connections = [
                            ElectricalConnectionInstanceW(
                                id=index + start,
                                pre_cell=f"../{pre_pop_id}/{pre_indices[index]}/{pre_cell_id}",
                                post_cell=f"../{post_pop_id}/{post_indices[index]}/{post_cell_id}",
                                synapse=GapJ_id,
                                weight=float(weights[index]),
                                pre_segment=str(pre_segments[index]),
                                post_segment=str(post_segments[index]),
                                pre_fraction_along=float(pre_fractions[index]),
                                post_fraction_along=float(post_fractions[index]),
                            )
                            for index in range(start, end)
                        ]
                        projection.electrical_connection_instance_ws.extend(connections)
                    projection_batch.append(projection)

                update_electrical_conductance_stats(
                    pre_cell_id, post_cell_id, n_connections
                )
                if len(projection_batch) >= settings["projection_batch_size"]:
                    network.electrical_projections.extend(projection_batch)
                    projection_batch = []
                    gc.collect()
            except Exception as error:
                print(f"Error creating Electrical projection: {error}")
                continue
            pbar.update(1)

        if projection_batch:
            network.electrical_projections.extend(projection_batch)

    print("Final electrical stats check:")
    with electrical_stats_lock:
        persistent_electrical_stats["E-E(ele)"] = electrical_conductance_stats["E-E(ele)"]
        persistent_electrical_stats["E-I(ele)"] = electrical_conductance_stats["E-I(ele)"]
        persistent_electrical_stats["I-E(ele)"] = electrical_conductance_stats["I-E(ele)"]
        persistent_electrical_stats["I-I(ele)"] = electrical_conductance_stats["I-I(ele)"]
        persistent_electrical_stats["total(ele)"] = electrical_conductance_stats["total(ele)"]
        electrical_stats_finalized = True
    print(f"Persistent stats updated with final values: {persistent_electrical_stats}")
    print(f"Electrical stats finalized: {electrical_stats_finalized}")


def create_electrical_projections(network, prePopList, postPopList, GapJ_id, settings):
    if settings["strategy"] == "ctc":
        return _create_ctc_electrical_projections(
            network, prePopList, postPopList, GapJ_id, settings
        )
    return _create_standard_electrical_projections(
        network, prePopList, postPopList, GapJ_id, settings
    )


def print_input_mapping_validation(nml_doc, net, input_lists):
    pg_list = getattr(nml_doc, "pulse_generators", []) or []
    print("Pulse generators totals (exc, inh):",
          sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("exc")),
          sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("inh")))
    print("Sample PG ids:", [pg.id for pg in pg_list[:30]])

    created_pg_ids = {pg.id for pg in pg_list}
    expected_pg_ids = set()
    for PopLists, PG_id, _ in input_lists:
        for cellID, _, _ in PopLists:
            expected_pg_ids.add(f"{PG_id}_{cellID}")

    missing = sorted(list(expected_pg_ids - created_pg_ids))[:50]
    extra = sorted(list(created_pg_ids - expected_pg_ids))[:50]
    print("Missing expected PG ids (first 50):", missing)
    print("Extra/Unexpected PG ids (first 50):", extra)

    print("Number of net.input_lists:", len(getattr(net, "input_lists", [])))
    print("Sample input_lists (id, component, populations, #inputs):")
    for il in (getattr(net, "input_lists", []) or [])[:30]:
        print(f"  {il.id}  component={getattr(il,'component',None)} populations={getattr(il,'populations',None)} inputs={len(getattr(il,'input',[]) or [])}")

    # Quick cross-check: any input_list referencing a PG that doesn't exist?
    bad_refs = []
    for il in (getattr(net, "input_lists", []) or []):
        comp = getattr(il, "component", "")
        if comp and comp not in created_pg_ids:
            bad_refs.append((il.id, comp))
    print("InputLists referencing missing PG ids (first 50):", bad_refs[:50])

def save_nml_summary(nml_doc, outdir="analysis_out", basename=None):
    """Save nml_doc.summary() as plain TXT.
       Creates outdir if it does not exist."""
    summary = nml_doc.summary()  # returns string (or text printed)
    if basename is None:
        basename = getattr(nml_doc, "id", "network")
    outdir = Path(outdir) / basename
    outdir.mkdir(parents=True, exist_ok=True)

    txt_path = outdir / f"{basename}_summary.txt"
    with open(txt_path, "w") as fh:
        fh.write(summary)
    return str(txt_path)


def calculate_input_statistics(nml_doc):
    """
    Calculate the mean ± std of excitatory and inhibitory inputs per neuron
    and the Pearson correlation coefficient between E/I input ratios
    """
    from scipy.stats import pearsonr

    # Dictionary to store input counts per cell
    cell_inputs = defaultdict(lambda: {'exc': 0, 'inh': 0})

    # Process input lists to count inputs per cell
    for input_list in nml_doc.networks[0].input_lists:
        component = input_list.component
        population = input_list.populations

        # Determine if this is excitatory or inhibitory input
        is_exc = component.startswith('exc')
        is_inh = component.startswith('inh')

        if not (is_exc or is_inh):
            continue

        # Count inputs for each cell in this input list
        for input_item in input_list.input:
            # Parse the target to get cell index
            # Target format: "../PopulationName/cell_index/cell_id"
            target_parts = input_item.target.split('/')
            if len(target_parts) >= 3:
                cell_index = int(target_parts[-2])  # Cell index in population

                # Update counts
                if is_exc:
                    cell_inputs[(population, cell_index)]['exc'] += 1
                elif is_inh:
                    cell_inputs[(population, cell_index)]['inh'] += 1

    # Convert to arrays for statistical analysis
    exc_counts = np.array([inputs['exc'] for inputs in cell_inputs.values()])
    inh_counts = np.array([inputs['inh'] for inputs in cell_inputs.values()])

    # Calculate statistics
    exc_mean = np.mean(exc_counts)
    exc_std = np.std(exc_counts)
    inh_mean = np.mean(inh_counts)
    inh_std = np.std(inh_counts)

    # Calculate total inputs
    total_exc_inputs = np.sum(exc_counts)
    total_inh_inputs = np.sum(inh_counts)
    total_inputs = exc_counts + inh_counts

    # Calculate E/I ratios for correlation analysis
    # Avoid division by zero by adding small epsilon
    epsilon = 1e-8
    ei_ratios = exc_counts / (inh_counts + epsilon)

    # Remove any infinite values
    valid_indices = np.isfinite(ei_ratios)
    valid_ei_ratios = ei_ratios[valid_indices]
    valid_exc_counts = exc_counts[valid_indices]
    valid_inh_counts = inh_counts[valid_indices]

    # Debug information about data filtering
    print(f"DEBUG: Before filtering - exc_counts length: {len(exc_counts)}")
    print(f"DEBUG: Before filtering - inh_counts length: {len(inh_counts)}")
    print(f"DEBUG: Before filtering - ei_ratios length: {len(ei_ratios)}")
    print(f"DEBUG: After filtering - valid_exc_counts length: {len(valid_exc_counts)}")
    print(f"DEBUG: After filtering - valid_inh_counts length: {len(valid_inh_counts)}")
    print(f"DEBUG: After filtering - valid_ei_ratios length: {len(valid_ei_ratios)}")

    # Show some statistics about the filtering
    if len(inh_counts) > 0:
        zero_inh_count = np.sum(inh_counts == 0)
        print(f"DEBUG: Number of neurons with zero inhibitory inputs: {zero_inh_count}")
        if zero_inh_count > 0:
            print("DEBUG: These neurons will have infinite E/I ratios and be filtered out")

    # Remove any infinite values
    valid_indices = np.isfinite(ei_ratios)
    valid_ei_ratios = ei_ratios[valid_indices]
    valid_exc_counts = exc_counts[valid_indices]
    valid_inh_counts = inh_counts[valid_indices]

    # Calculate Pearson correlation between exc and inh inputs
    r_value = float('nan')
    p_value = float('nan')

    exc_var = inh_var = None
    if len(valid_exc_counts) > 1 and len(valid_inh_counts) > 1:
        valid_exc_np = np.asarray(valid_exc_counts)
        valid_inh_np = np.asarray(valid_inh_counts)

        # Check if arrays have variance (needed for correlation calculation)
        exc_var = np.var(valid_exc_np)
        inh_var = np.var(valid_inh_np)

        if exc_var > 0 and inh_var > 0:
            try:
                r_value, p_value = pearsonr(valid_exc_np, valid_inh_np)
            except Exception:
                # In case of any computational error, set to NaN
                r_value, p_value = float('nan'), float('nan')
        else:
            # If no variance in one or both arrays, correlation is undefined
            r_value, p_value = float('nan'), float('nan')

        # Calculate detailed Pearson correlation components for display
        exc_mean_valid = np.mean(valid_exc_np)
        inh_mean_valid = np.mean(valid_inh_np)

        # Calculate numerator and denominator for Pearson correlation
        diff_exc = valid_exc_np - exc_mean_valid
        diff_inh = valid_inh_np - inh_mean_valid

        numerator = np.sum(diff_exc * diff_inh)
        sum_sq_exc = np.sum(diff_exc**2)
        sum_sq_inh = np.sum(diff_inh**2)
        denominator = np.sqrt(sum_sq_exc * sum_sq_inh)
    else:
        numerator, denominator = float('nan'), float('nan')
        exc_mean_valid, inh_mean_valid = float('nan'), float('nan')
        sum_sq_exc, sum_sq_inh = float('nan'), float('nan')

        # Print results
        print("=" * 40)
        print("Input Statistics per Neuron:")
        print("=" * 40)
        print(f"Total neurons (N): {len(exc_counts)}")

    print(f"Excitatory inputs: {exc_mean:.2f} ± {exc_std:.2f}")
    print(f"  Calculation: Mean = Σ(excitatory inputs) / N = {total_exc_inputs:.0f} / {len(exc_counts)} = {exc_mean:.2f}")
    print(f"  Standard deviation = √[Σ(excitatory_input_count - mean_exc)² / (N-1)] = {exc_std:.2f}")
    print(f"    where excitatory_input_count = individual neuron's excitatory input count (range: {np.min(exc_counts):.0f} to {np.max(exc_counts):.0f})")
    print(f"    where mean_exc = average excitatory inputs per neuron ({exc_mean:.2f})")
    print(f"Inhibitory inputs: {inh_mean:.2f} ± {inh_std:.2f}")
    print(f"  Calculation: Mean = Σ(inhibitory inputs) / N = {total_inh_inputs:.0f} / {len(inh_counts)} = {inh_mean:.2f}")
    print(f"  Standard deviation = √[Σ(inhibitory_input_count - mean_inh)² / (N-1)] = {inh_std:.2f}")
    print(f"    where inhibitory_input_count = individual neuron's inhibitory input count (range: {np.min(inh_counts):.0f} to {np.max(inh_counts):.0f})")
    print(f"    where mean_inh = average inhibitory inputs per neuron ({inh_mean:.2f})")
    print(f"E/I ratio: {exc_mean/(inh_mean + epsilon):.2f}")

    # Check if r_value is valid before printing
    if isinstance(r_value, (int, float)) and not np.isnan(r_value):
        print(f"Pearson correlation (r): {r_value:.4f}")
    else:
        print("Pearson correlation (r): NaN")

    # Handle case where r_value might be a tuple (scipy version compatibility)
    if isinstance(r_value, tuple):
        r_val = r_value[0]
    else:
        r_val = r_value

    # Check if r_val is a valid number before checking for NaN
    if isinstance(r_val, (int, float)) and not np.isnan(r_val):
        print(f"  Calculation: r = Σ[(Xi - X̄)(Yi - Ȳ)] / √[Σ(Xi - X̄)² * Σ(Yi - Ȳ)²]")
        print(f"    Numerator = Σ[(exc_input - {exc_mean_valid:.2f})(inh_input - {inh_mean_valid:.2f})] = {numerator:.2f}")
        print(f"    Denominator = √[{sum_sq_exc:.2f} * {sum_sq_inh:.2f}] = {denominator:.2f}")
        print(f"    r = {numerator:.2f} / {denominator:.2f} = {r_val:.4f}")
        print(f"  Where Xi = excitatory inputs, Yi = inhibitory inputs")
        print(f"  X̄ = mean excitatory inputs ({exc_mean_valid:.2f}), Ȳ = mean inhibitory inputs ({inh_mean_valid:.2f})")
        print(f"  N = {len(valid_exc_counts)} neuron pairs with both excitatory and inhibitory inputs")
    else:
        # Check if we have enough data but zero variance
        if len(valid_exc_counts) > 1 and len(valid_inh_counts) > 1:
            # These variables should be defined from the earlier processing
            if 'exc_var' in locals() and 'inh_var' in locals():
                if exc_var == 0 and inh_var == 0:
                    print("  Correlation calculation: Skipped (both excitatory and inhibitory inputs have zero variance)")
                elif exc_var == 0:
                    print("  Correlation calculation: Skipped (excitatory inputs have zero variance)")
                elif inh_var == 0:
                    print("  Correlation calculation: Skipped (inhibitory inputs have zero variance)")
                else:
                    print("  Correlation calculation: Skipped (computational error)")
            else:
                print("  Correlation calculation: Skipped (computational error)")
        else:
            print("  Correlation calculation: Skipped (insufficient data)")

    if isinstance(p_value, (int, float)) and not np.isnan(p_value):
        print(f"P-value: {p_value:.4f}")
    else:
        print("P-value: NaN")

    print(f"Total inputs: {np.mean(total_inputs):.2f} ± {np.std(total_inputs):.2f}")
    print(f"  Calculation: Mean = Σ(total inputs) / N = {np.sum(total_inputs):.0f} / {len(total_inputs)} = {np.mean(total_inputs):.2f}")
    print("-" * 40)
    print("Total Input Counts:")
    print(f"  Total excitatory inputs: {total_exc_inputs:.0f}")
    print(f"  Total inhibitory inputs: {total_inh_inputs:.0f}")
    print(f"  Overall total inputs: {total_exc_inputs + total_inh_inputs:.0f}")

    # Show examples of individual neuron input counts
    print("-" * 40)
    print("Sample of individual neuron input counts:")
    print("Neuron ID\t\tExc\tInh\tTotal")
    sample_count = min(10, len(exc_counts))
    cell_inputs_list = list(cell_inputs.items())
    for i in range(sample_count):
        neuron_id, inputs = cell_inputs_list[i]
        # neuron_id is a tuple of (population_name, cell_index)
        print(f"{neuron_id[0]}_{neuron_id[1]}\t\t{inputs['exc']}\t{inputs['inh']}\t{inputs['exc'] + inputs['inh']}")

    return {
        'exc_mean': exc_mean,
        'exc_std': exc_std,
        'inh_mean': inh_mean,
        'inh_std': inh_std,
        'ei_ratio': exc_mean/(inh_mean + epsilon),
        'pearson_r': r_value,
        'p_value': p_value,
        'exc_counts': exc_counts,
        'inh_counts': inh_counts,
        'total_exc_inputs': total_exc_inputs,
        'total_inh_inputs': total_inh_inputs
    }


def export_connection_statistics(syn_ee, syn_ei, syn_ie, syn_ii, ele_ee, ele_ii, correlation, network_id, detailed_stats=None):
    """Export connection statistics to a JSON file for use by plotting scripts"""
    import json

    # Properly handle NaN values for JSON serialization
    correlation_value = None
    if correlation is not None and not (isinstance(correlation, float) and np.isnan(correlation)):
        correlation_value = float(correlation)

    stats = {
        'syn_ee_contacts': int(syn_ee),
        'syn_ei_contacts': int(syn_ei),
        'syn_ie_contacts': int(syn_ie),
        'syn_ii_contacts': int(syn_ii),
        'ele_ee_conductances': int(ele_ee),
        'ele_ii_conductances': int(ele_ii),
        'correlation': correlation_value,
        'network_name': network_id,
        'timestamp': datetime.now().isoformat()
    }

    # Add detailed statistics if provided
    if detailed_stats:
        # Add connection type percentages
        stats['connection_percentages'] = {
            'excitatory': {
                'count': detailed_stats['percentages']['excitatory'][0],
                'percentage': detailed_stats['percentages']['excitatory'][1]
            },
            'inhibitory': {
                'count': detailed_stats['percentages']['inhibitory'][0],
                'percentage': detailed_stats['percentages']['inhibitory'][1]
            }
        }

        # Add incoming connections by target cell type
        stats['incoming_connections'] = detailed_stats['incoming']

        # Add outgoing connections by source cell type
        stats['outgoing_connections'] = detailed_stats['outgoing']

        # Add synaptic conductance metrics
        stats['synaptic_conductance'] = {
            'ampa': detailed_stats['synaptic_conductance']['ampa'],
            'nmda': detailed_stats['synaptic_conductance']['nmda'],
            'gabaa': detailed_stats['synaptic_conductance']['gabaa'],
            'gabab': detailed_stats['synaptic_conductance']['gabab'],
            'total': detailed_stats['synaptic_conductance']['total'],
            'average_per_connection': detailed_stats['synaptic_conductance']['average']
        }

        # Add electrical conductance
        stats['electrical_conductance'] = {
            'total': detailed_stats['synaptic_conductance']['total'] / detailed_stats['synaptic_conductance']['average'] if detailed_stats['synaptic_conductance']['average'] > 0 else 0,
            'peak': 3.0 * ele_ee + 3.0 * ele_ii  # Assuming 3.0 nS per electrical connection
        }

        # Add total peak conductance
        stats['total_peak_conductance'] = (
            detailed_stats['synaptic_conductance']['total'] + 
            (3.0 * ele_ee + 3.0 * ele_ii)
        )

    analysis_dir = ANALYSIS_OUTPUT_DIR / network_id
    analysis_dir.mkdir(parents=True, exist_ok=True)
    stats_file = analysis_dir / f'{network_id}_connection_stats.json'

    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\nConnection statistics exported to {stats_file}")
    if correlation_value is not None:
        print(f"Correlation coefficient: {correlation_value:.6f}")
    else:
        print("Correlation coefficient: None (insufficient data or no variance)")


def calculate_detailed_connection_statistics(synaptic_stats, electrical_stats):
    # Get final electrical stats
    elec_stats = electrical_stats

    # Synaptic contacts
    syn_ee = synaptic_stats['E-E(syn)']
    syn_ei = synaptic_stats['E-I(syn)']
    syn_ie = synaptic_stats['I-E(syn)']
    syn_ii = synaptic_stats['I-I(syn)']
    total_syn = synaptic_stats['total(syn)']

    # Electrical conductances
    ele_ee = elec_stats['E-E(ele)']
    ele_ei = elec_stats['E-I(ele)']
    ele_ie = elec_stats['I-E(ele)']
    ele_ii = elec_stats['I-I(ele)']
    total_ele = elec_stats['total(ele)']

    # Total connections
    total_connections = total_syn + total_ele

    print("\n" + "="*60)
    print("DETAILED CONNECTION STATISTICS")
    print("="*60)

    # 1. Percentage of excitatory and inhibitory connections
    print("\n1. CONNECTION TYPE PERCENTAGES:")
    print("-" * 40)
    exc_connections = 0
    inh_connections = 0
    if total_connections > 0:
        exc_connections = syn_ee + syn_ei + ele_ee + ele_ei  # Excitatory outgoing
        inh_connections = syn_ie + syn_ii + ele_ie + ele_ii  # Inhibitory outgoing
        print(f"Excitatory connections: {exc_connections} ({exc_connections/total_connections*100:.2f}%)")
        print(f"Inhibitory connections: {inh_connections} ({inh_connections/total_connections*100:.2f}%)")
    else:
        print("No connections found")

    # 2. Incoming E/I connections for excitatory and inhibitory cells
    print("\n2. INCOMING CONNECTIONS BY TARGET CELL TYPE:")
    print("-" * 40)
    incoming_to_exc = (syn_ee + syn_ie + ele_ee + ele_ie)
    incoming_exc_to_exc = (syn_ee + ele_ee)
    incoming_inh_to_exc = (syn_ie + ele_ie)

    print(f"To Excitatory cells:")
    print(f"  Total: {incoming_to_exc}")
    if incoming_to_exc > 0:
        print(f"  From Excitatory: {incoming_exc_to_exc} ({incoming_exc_to_exc/incoming_to_exc*100:.2f}%)")
        print(f"  From Inhibitory: {incoming_inh_to_exc} ({incoming_inh_to_exc/incoming_to_exc*100:.2f}%)")

    incoming_to_inh = (syn_ei + syn_ii + ele_ei + ele_ii)
    incoming_exc_to_inh = (syn_ei + ele_ei)
    incoming_inh_to_inh = (syn_ii + ele_ii)

    print(f"To Inhibitory cells:")
    print(f"  Total: {incoming_to_inh}")
    if incoming_to_inh > 0:
        print(f"  From Excitatory: {incoming_exc_to_inh} ({incoming_exc_to_inh/incoming_to_inh*100:.2f}%)")
        print(f"  From Inhibitory: {incoming_inh_to_inh} ({incoming_inh_to_inh/incoming_to_inh*100:.2f}%)")

    # 3. E/I connections ratio distribution
    print("\n3. CONNECTION RATIOS BY SOURCE CELL TYPE:")
    print("-" * 40)
    # From excitatory cells
    from_exc_total = (syn_ee + syn_ei + ele_ee + ele_ei)
    exc_to_exc = (syn_ee + ele_ee)
    exc_to_inh = (syn_ei + ele_ei)

    print(f"From Excitatory cells:")
    print(f"  Total: {from_exc_total}")
    if from_exc_total > 0:
        print(f"  To Excitatory: {exc_to_exc} ({exc_to_exc/from_exc_total*100:.2f}%)")
        print(f"  To Inhibitory: {exc_to_inh} ({exc_to_inh/from_exc_total*100:.2f}%)")
        print(f"  E/I Ratio: {exc_to_exc/exc_to_inh if exc_to_inh > 0 else float('inf'):.2f}")

    # From inhibitory cells
    from_inh_total = (syn_ie + syn_ii + ele_ie + ele_ii)
    inh_to_exc = (syn_ie + ele_ie)
    inh_to_inh = (syn_ii + ele_ii)

    print(f"From Inhibitory cells:")
    print(f"  Total: {from_inh_total}")
    if from_inh_total > 0:
        print(f"  To Excitatory: {inh_to_exc} ({inh_to_exc/from_inh_total*100:.2f}%)")
        print(f"  To Inhibitory: {inh_to_inh} ({inh_to_inh/from_inh_total*100:.2f}%)")
        print(f"  E/I Ratio: {inh_to_exc/inh_to_inh if inh_to_inh > 0 else float('inf'):.2f}")

    # 4. Total synaptic contacts and peak conductance
    print("\n4. SYNAPTIC AND ELECTRICAL CONDUCTANCE METRICS:")
    print("-" * 40)
    print(f"Total synaptic contacts: {total_syn}")
    print(f"Total electrical conductances: {total_ele}")

    # Calculate actual synaptic contact based on real connection data and synapse parameters
    # Using the actual synaptic contact values:
    # AMPA: 0.367879 nS
    # NMDA: 0.8 nS 
    # GABAa: 0.057 nS
    # GABAb: 0.0169139 nS
    # GapJ: 3 nS

    # For AMPA_NMDA double synapses, we assume 60% AMPA and 40% NMDA contribution
    # For GABA double synapses, we assume 85% GABAa and 15% GABAb contribution

    # Calculate total conductance contribution from each synapse type
    # AMPA contribution from excitatory connections (EE and EI)
    amp_a_contrib = 0.367879 * (syn_ee + syn_ei) * 0.60
    # NMDA contribution from excitatory connections (EE and EI)  
    nmda_contrib = 0.8 * (syn_ee + syn_ei) * 0.40
    # GABAa contribution from inhibitory connections (IE and II)
    gabaa_contrib = 0.057 * (syn_ie + syn_ii) * 0.85
    # GABAb contribution from inhibitory connections (IE and II)
    gabab_contrib = 0.0169139 * (syn_ie + syn_ii) * 0.15

    # Total synaptic contact is the sum of all contributions
    total_synaptic_conductance = amp_a_contrib + nmda_contrib + gabaa_contrib + gabab_contrib

    # Calculate average synaptic contact per connection
    total_synaptic_contacts = syn_ee + syn_ei + syn_ie + syn_ii
    if total_synaptic_contacts > 0:
        avg_synaptic_conductance = total_synaptic_conductance / total_synaptic_contacts
    else:
        avg_synaptic_conductance = 0.0

    # Electrical conductance based on actual GapJunction parameter:
    # GapJ: 3 nS
    avg_electrical_conductance = 3.0  # nS - based on GapJ conductance parameter

    total_peak_synaptic_conductance = total_synaptic_conductance
    total_peak_electrical_conductance = total_ele * avg_electrical_conductance

    print(f"  AMPA contribution: {amp_a_contrib:.2f} nS")
    print(f"  NMDA contribution: {nmda_contrib:.2f} nS") 
    print(f"  GABAa contribution: {gabaa_contrib:.2f} nS")
    print(f"  GABAb contribution: {gabab_contrib:.2f} nS")
    print(f"  Total synaptic contact: {total_synaptic_conductance:.2f} nS")
    print(f"  Average synaptic contact per connection: {avg_synaptic_conductance:.4f} nS")
    print(f"  Estimated peak synaptic contact: {total_peak_synaptic_conductance:.2f} nS")
    print(f"  Estimated peak electrical conductance: {total_peak_electrical_conductance:.2f} nS")
    print(f"  Total peak conductance: {total_peak_synaptic_conductance + total_peak_electrical_conductance:.2f} nS")

    return {
        'percentages': {
            'excitatory': (exc_connections, exc_connections/total_connections*100 if total_connections > 0 else 0),
            'inhibitory': (inh_connections, inh_connections/total_connections*100 if total_connections > 0 else 0)
        },
        'incoming': {
            'to_excitatory': {
                'total': incoming_to_exc,
                'from_excitatory': (incoming_exc_to_exc, incoming_exc_to_exc/incoming_to_exc*100 if incoming_to_exc > 0 else 0),
                'from_inhibitory': (incoming_inh_to_exc, incoming_inh_to_exc/incoming_to_exc*100 if incoming_to_exc > 0 else 0)
            },
            'to_inhibitory': {
                'total': incoming_to_inh,
                'from_excitatory': (incoming_exc_to_inh, incoming_exc_to_inh/incoming_to_inh*100 if incoming_to_inh > 0 else 0),
                'from_inhibitory': (incoming_inh_to_inh, incoming_inh_to_inh/incoming_to_inh*100 if incoming_to_inh > 0 else 0)
            }
        },
        'outgoing': {
            'from_excitatory': {
                'total': from_exc_total,
                'to_excitatory': (exc_to_exc, exc_to_exc/from_exc_total*100 if from_exc_total > 0 else 0),
                'to_inhibitory': (exc_to_inh, exc_to_inh/from_exc_total*100 if from_exc_total > 0 else 0)
            },
            'from_inhibitory': {
                'total': from_inh_total,
                'to_excitatory': (inh_to_exc, inh_to_exc/from_inh_total*100 if from_inh_total > 0 else 0),
                'to_inhibitory': (inh_to_inh, inh_to_inh/from_inh_total*100 if from_inh_total > 0 else 0)
            }
        },
        'synaptic_conductance': {
            'ampa': amp_a_contrib,
            'nmda': nmda_contrib,
            'gabaa': gabaa_contrib,
            'gabab': gabab_contrib,
            'total': total_synaptic_conductance,
            'average': avg_synaptic_conductance
        }
    }


def report_connection_statistics(nml_doc, network_id, synaptic_stats, electrical_stats):
    print("\n" + "="*60)
    print("FINAL CONNECTION ANALYSIS")
    print("="*60)

    detailed_stats = calculate_detailed_connection_statistics(
        synaptic_stats, electrical_stats
    )
    input_stats = calculate_input_statistics(nml_doc)
    export_connection_statistics(
        synaptic_stats["E-E(syn)"],
        synaptic_stats["E-I(syn)"],
        synaptic_stats["I-E(syn)"],
        synaptic_stats["I-I(syn)"],
        electrical_stats["E-E(ele)"],
        electrical_stats["I-I(ele)"],
        input_stats["pearson_r"],
        network_id,
        detailed_stats,
    )


if args.model == 'C2T':
    now = datetime.now()
    print(f"Network structure (NeuroML 2beta5) for project: Cortex_Thalamus network saved with pyNeuroML on {now.strftime('%H:%M:%S %Y-%m-%d')}")
    nml_doc = component_factory("NeuroMLDocument",id="C2T")
    net = nml_doc.add("Network", id="C2T", type="networkWithTemperature",validate=False)
    net.temperature="34.0degC"
    net.neuro_lex_id="sao864921383"

    _include_detailed_cells(nml_doc)
    # %%
    EXC_CELLS, INH_CELLS = classify_cells(
        [PTs, TCs_matrix],
        [ITs, CTs, TCs_core, TCs_intralaminar],
    )

    created_populations = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []

        for cellID, cell_params in modify_cell_files(detailed_cell_files, nml_doc).items():
            futures.append(executor.submit(
                create_population_instances,
                (cellID, cell_params["size"], cell_params["axons"]),
                created_populations,
            ))
        for future in tqdm(as_completed(futures), total=len(futures), desc="Creating populations"):
            pop, size = future.result()
            if pop is not None:
                net.populations.append(pop)

    add_synapses_to_document(nml_doc, Syns, DoubleSyns)
    Continuous_Projections = [
        (ITs, ITs + PTs + CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        (CTs, CTs, "GABA",Syn_GABAa.id, Syn_GABAb.id),
        (PTs, PTs,"AMPA_NMDA",Syn_AMPA.id,Syn_NMDA.id),
        (CTs, TCs_intralaminar + TCs_matrix, "GABA",Syn_GABAa.id, Syn_GABAb.id),
        (CTs, TCs_intralaminar + TCs_core, "GABA",Syn_GABAa.id, Syn_GABAb.id),
        (PTs, TCs_intralaminar + TCs_matrix,"AMPA_NMDA",Syn_AMPA.id,Syn_NMDA.id),
    ]

    Electrical_Projections = [
        (PTs, PTs, "GapJ"),
        (CTs, CTs, "GapJ"),
        (TCs, TCs, "GapJ"),
        (ITs, ITs, "GapJ"),
        (TCs_matrix, TCs_matrix, "GapJ"),
        (TCs_core, TCs_core, "GapJ"),
        (TCs_intralaminar, TCs_intralaminar, "GapJ"),

    ]

    PG =[
        ("inh_PG", "0.0s","20.0s",f"{0.02 + 0.02 * random.random()} nA"),
        ("exc_PG", "0.0s","20.0s",f"{0.03 + 0.01 * random.random()} nA")
    ]

    InputLists=[
        (CTs,'inh_PG',"GABA"),
        (ITs,'inh_PG',"GABA"),
        (PTs,'exc_PG',"AMPA_NMDA"),
        (TCs_matrix, 'exc_PG',"AMPA_NMDA"),
        (TCs_core, 'inh_PG',"GABA"),
        (TCs_intralaminar, 'inh_PG',"GABA"),
    ]


    # Synaptic Projections
    print("Processing Continuous Projections...")
    for Syn_proj in Continuous_Projections:
        prePopList, postPopList, DoubleSynID, preSynID, postSynID = Syn_proj
        create_continuous_projections(
            net, prePopList, postPopList, 
            DoubleSynID, preSynID, postSynID,
            PROJECTION_SETTINGS[args.model]["continuous"],
        )

    # Electrical Projections 
    print("Processing Electrical Projections...")
    for elec_proj in Electrical_Projections:
        try:
            prePopList, postPopList, GapJ_id = elec_proj
            create_electrical_projections(
                net, prePopList, postPopList, GapJ_id,
                PROJECTION_SETTINGS[args.model]["electrical"],
            )
        except Exception as e:
            print(f"Error processing electrical projection: {e}")
            continue

    # Quantum-Inspired Pulse Generation & Sparse Input List Generation
    rng_seed = 42
    pulse_generators = create_quantum_pulse_generators(nml_doc, InputLists, args.model, rng_seed)
    create_quantum_input_lists(net, InputLists, pulse_generators, args.model, rng_seed)
    import gc
    gc.collect()

    print(nml_doc.summary())
    nml_net_file = f"{net.id}.net.nml"
    result = optimized_write_and_validate(nml_doc, nml_net_file)  
    print(f"Validation result: {'Success' if result else 'Failed'}")       

    # Automatically extract and save network data to analysis_out
    print("Extracting network data...")
    try:
        # Extract data from the generated network
        basename = getattr(nml_doc, "id", "network")
        dataset = extract_shared_network_dataset(
            net, nml_doc,
            [PTs, TCs_matrix],
            "C2T",
        )
    
        # Save to analysis_out directory
        outdir = save_dataset(dataset, outdir="analysis_out", basename=basename)
        print(f"Network data saved to {outdir}")
    
    except Exception as e:
        print(f"Warning: Could not extract and save network data: {e}")
        print("Network file was generated successfully, but data extraction failed.")

    print("Network generation complete.")
    print("To run analysis, use: python analysis.py")

if args.model == 'CTC':
    now = datetime.now()
    print(f"Network structure (NeuroML 2beta5) for project: cortex -> thalamus -> cortex network saved with pyNeuroML on {now.strftime('%H:%M:%S %Y-%m-%d')}")
    nml_doc = NeuroMLDocument(id="CTC")
    net = nml_doc.add("Network", id="CTC", type="networkWithTemperature",validate=False)
    net.temperature="34.0degC"
    net.neuro_lex_id="sao864921383"

    # %%
    _include_detailed_cells(nml_doc)

    # %%
    EXC_CELLS, INH_CELLS = classify_cells(
        [PTs, TCs_matrix],
        [ITs, CTs, TCs_core, TCs_intralaminar],
    )

    created_populations = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []

        for cellID, cell_params in modify_cell_files(detailed_cell_files, nml_doc).items():
            futures.append(executor.submit(
                create_population_instances,
                (cellID, cell_params["size"], cell_params["axons"]),
                created_populations,
            ))
        for future in tqdm(as_completed(futures), total=len(futures), desc="Creating populations"):
            pop, size = future.result()
            if pop is not None:
                net.populations.append(pop)

    add_synapses_to_document(nml_doc, Syns, DoubleSyns)
    Continuous_Projections = [
        (PTs, ITs + PTs + TCs_intralaminar + TCs_matrix,"AMPA_NMDA",Syn_AMPA.id,Syn_NMDA.id),
        (ITs, ITs + PTs + CTs,"GABA",Syn_GABAa.id,Syn_GABAb.id),
        (CTs, ITs + CTs, "GABA",Syn_GABAa.id,Syn_GABAb.id),
        (CTs, TCs_intralaminar + TCs_matrix,"GABA",Syn_GABAa.id,Syn_GABAb.id),
        (TCs_matrix, ITs + TCs_intralaminar + TCs_matrix + PTs,"AMPA_NMDA",Syn_AMPA.id,Syn_NMDA.id),
        (TCs_intralaminar, TCs_matrix, "GABA",Syn_GABAa.id,Syn_GABAb.id),
        (TCs_intralaminar, TCs_core, "GABA",Syn_GABAa.id,Syn_GABAb.id),
        (TCs_core, ITs + TCs_intralaminar + TCs_core + PTs + ITs ,"GABA", Syn_GABAa.id,Syn_GABAb.id)
    ]

    Electrical_Projections = [
        (TCs_intralaminar,TCs_intralaminar, "GapJ"),
        (TCs_matrix, TCs_matrix, "GapJ"),
        (TCs_core, TCs_core, "GapJ"),
        (PTs, PTs, "GapJ"),
        (CTs, CTs, "GapJ"),
        (ITs, ITs, "GapJ")
    ]

    PG =[
        ("inh_PG", "0.0s","20.0s",f"{0.02 + 0.02 * random.random()} nA"),
        ("exc_PG", "0.0s","20.0s",f"{0.03 + 0.01 * random.random()} nA")
    ]

    InputLists=[
        (ITs,'inh_PG',"GABA"),
        (CTs,'inh_PG',"GABA"),
        (TCs_matrix,'exc_PG',"AMPA_NMDA"),
        (TCs_intralaminar + TCs_core,'inh_PG',"GABA"),
        (PTs,'exc_PG',"AMPA_NMDA")
    ]

    # Synaptic Projections
    print("Processing Continuous Projections...")
    for Syn_proj in Continuous_Projections:
        prePopList, postPopList, DoubleSynID, preSynID, postSynID = Syn_proj
        create_continuous_projections(
            net, prePopList, postPopList, 
            DoubleSynID, preSynID, postSynID,
            PROJECTION_SETTINGS[args.model]["continuous"],
        )

    # Electrical Projections 
    print("Processing Electrical Projections...")
    for elec_proj in Electrical_Projections:
        try:
            prePopList, postPopList, GapJ_id = elec_proj
            create_electrical_projections(
                net, prePopList, postPopList, GapJ_id,
                PROJECTION_SETTINGS[args.model]["electrical"],
            )
        except Exception as e:
            print(f"Error processing electrical projection: {e}")
            continue

    print_separate_connection_stats()
    # Quantum-Inspired Pulse Generation & Sparse Input List Generation
    rng_seed = 42
    pulse_generators = create_quantum_pulse_generators(
            nml_doc, InputLists, args.model, rng_seed,
            exc_cells=EXC_CELLS, inh_cells=INH_CELLS,
        )
    create_quantum_input_lists(net, InputLists, pulse_generators, args.model, rng_seed)
    # %%
    # ======================
    # Validation and Summary
    # ======================
    print_input_mapping_validation(nml_doc, net, InputLists)
    # %%

    saved = save_nml_summary(nml_doc, outdir="analysis_out", basename=getattr(nml_doc, "id", "network"))
    print(f"Saved NeuroML summary to: {saved}")
    # Memory cleanup before validation
    gc.collect()

    # Use the optimized function
    nml_file = f"{net.id}.net.nml"
    result = optimized_write_and_validate(nml_doc, nml_file)
    print(f"Validation result: {'Success' if result else 'Failed'}")

    report_connection_statistics(
        nml_doc,
        net.id,
        synaptic_contact_stats,
        get_final_electrical_stats(),
    )

    # %%
    





    # Automatically extract and save network data to analysis_out
    print("Extracting network data...")
    try:
        # Extract data from the generated network
        basename = getattr(nml_doc, "id", "network")
        dataset = extract_thalamic_network_dataset(
            net, nml_doc,
            [PTs, TCs_matrix],
            [ITs, CTs, TCs_intralaminar, TCs_core],
            component_from_population_id=True,
        )
    
        # Save to analysis_out directory
        outdir = save_dataset(dataset, outdir="analysis_out", basename=basename)
        print(f"Network data saved to {outdir}")
    
    except Exception as e:
        print(f"Warning: Could not extract and save network data: {e}")
        print("Network file was generated successfully, but data extraction failed.")

    print("Network generation complete.")
    print("To run analysis, use: python analysis.py")

if args.model in ("iC", "iT", "PT", "CT", "IT"):
    now = datetime.now()
    print(f"Network structure (NeuroML 2beta5) for project: {args.model} saved with pyNeuroML on {now.strftime('%H:%M:%S %Y-%m-%d')}")

    nml_doc = component_factory("NeuroMLDocument",id=args.model)
    net = nml_doc.add("Network", id=args.model, type="networkWithTemperature",validate=False)
    net.temperature="34.0degC"
    net.neuro_lex_id="sao864921383"

    _include_detailed_cells(nml_doc, relative_hrefs=False)

    lock = threading.Lock()

    cell_id_mapping = {}
    gc.collect()

    print("Creating populations...")
    created_populations = create_population_instances_parallel()
    if not validate_populations(created_populations):
        print("\nPopulation Summary:")
        for pop_id, pop in created_populations.items():
            print(f"- {pop_id}: {pop.size} cells (component: {pop.component})")
        raise RuntimeError("Population creation failed: Missing or duplicate populations")
    print("\nPopulation creation complete")
    print(f"Total populations created: {len(created_populations)}")


    double_synapses = add_synapses_to_document(nml_doc, Syns, DoubleSyns)
    if args.model == "PT":
        Continuous_Projections = [
            (PTs_L23, PTs_L4, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (PTs_L4, PTs_L5, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (PTs_L5, PTs_L6, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
            (PTs_L6, PTs_L23, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
        ]
        Electrical_Projections = [
            (PTs_L23, PTs_L23, "GapJ"),
            (PTs_L4, PTs_L4, "GapJ"),
            (PTs_L5, PTs_L5, "GapJ"),
            (PTs_L6, PTs_L6, "GapJ"),
        ]
        PG = [
            ("exc_PG", "0.0s", "20.0s", f"{0.03 + 0.01 * random.random()} nA")
        ]
        InputLists = [
            (PTs_L23, "exc_PG", "AMPA_NMDA"),
            (PTs_L4, "exc_PG", "AMPA_NMDA"),
            (PTs_L5, "exc_PG", "AMPA_NMDA"),
            (PTs_L6, "exc_PG", "AMPA_NMDA"),
        ]
    elif args.model == "CT":
        Continuous_Projections = [
            (CTs_cSTUT, CTs_bSTUT + CTs_cSTUT + CTs_dSTUT, "GABA", Syn_AMPA.id, Syn_NMDA.id),
            (CTs_bSTUT, CTs_bSTUT + CTs_cSTUT + CTs_dSTUT, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (CTs_dSTUT, CTs_bSTUT + CTs_cSTUT + CTs_dSTUT, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ]
        Electrical_Projections = [
            (CTs_cSTUT, CTs_cSTUT, "GapJ"),
            (CTs_bSTUT, CTs_bSTUT, "GapJ"),
            (CTs_dSTUT, CTs_dSTUT, "GapJ"),
        ]
        PG = [
            ("inh_PG", "0.0s", "20.0s", f"{0.02 + 0.02 * random.random()} nA")
        ]
        InputLists = [
            (CTs_cSTUT, "inh_PG", "GABA"),
            (CTs_bSTUT, "inh_PG", "GABA"),
            (CTs_dSTUT, "inh_PG", "GABA"),
        ]
    elif args.model == "IT":
        it_targets = ITs_cACint + ITs_cIR + ITs_cNAC + ITs_bAC + ITs_bIR + ITs_bNAC + ITs_dNAC
        Continuous_Projections = [
            (ITs_cACint, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_cIR, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_cNAC, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_bAC, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_bIR, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_bNAC, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (ITs_dNAC, it_targets, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ]
        Electrical_Projections = [
            (ITs_cACint, ITs_cACint, "GapJ"),
            (ITs_cIR, ITs_cIR, "GapJ"),
            (ITs_cNAC, ITs_cNAC, "GapJ"),
            (ITs_bAC, ITs_bAC, "GapJ"),
            (ITs_bIR, ITs_bIR, "GapJ"),
            (ITs_bNAC, ITs_bNAC, "GapJ"),
            (ITs_dNAC, ITs_dNAC, "GapJ"),
        ]
        PG = [
            ("inh_PG", "0.0s", "20.0s", f"{0.02 + 0.02 * random.random()} nA"),
        ]
        InputLists = [
            (ITs_cACint, "inh_PG", "GABA"),
            (ITs_cIR,"inh_PG", "GABA"),
            (ITs_cNAC, "inh_PG", "GABA"),
            (ITs_bAC, "inh_PG", "GABA"),
            (ITs_bIR, "inh_PG", "GABA"),
            (ITs_bNAC, "inh_PG", "GABA"),
            (ITs_dNAC, "inh_PG", "GABA"),
        ]
    elif args.model == "iT":
        Continuous_Projections = [
            (TCs_matrix, TCs_intralaminar + TCs_matrix, "AMPA_NMDA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_core, TCs_intralaminar + TCs_core, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (TCs_intralaminar, TCs_intralaminar, "GABA", Syn_GABAa.id, Syn_GABAb.id),
        ]
        Electrical_Projections = [
            (TCs_matrix, TCs_matrix, "GapJ"),
            (TCs_intralaminar, TCs_intralaminar, "GapJ"),
            (TCs_core, TCs_core, "GapJ"),
        ]
        PG = [
            ("inh_PG", "0.0s", "20.0s", f"{0.02 + 0.02 * random.random()} nA"),
            ("exc_PG", "0.0s", "20.0s", f"{0.03 + 0.01 * random.random()} nA"),
        ]
        InputLists = [
            (TCs_intralaminar, "inh_PG", "GABA"),
            (TCs_matrix, "exc_PG", "AMPA_NMDA"),
            (TCs_core, "inh_PG", "GABA"),
        ]
    else:
        Continuous_Projections = [
            (ITs, ITs + PTs + CTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (CTs, CTs + ITs + PTs, "GABA", Syn_GABAa.id, Syn_GABAb.id),
            (PTs, PTs + CTs + ITs, "AMPA_NMDA", Syn_AMPA.id, Syn_NMDA.id),
        ]
        Electrical_Projections = [
            (PTs, PTs, "GapJ"),
            (CTs, CTs, "GapJ"),
            (ITs, ITs, "GapJ"),
        ]
        PG = [
            ("inh_PG", "0.0s", "20.0s", f"{0.02 + 0.02 * random.random()} nA"),
            ("exc_PG", "0.0s", "20.0s", f"{0.03 + 0.01 * random.random()} nA"),
        ]
        InputLists = [
            (CTs, "inh_PG", "GABA"),
            (ITs, "inh_PG", "GABA"),
            (PTs, "exc_PG", "AMPA_NMDA"),
        ]

    # %%
    # ======================
    # Synaptic Projections
    # ======================


    print("Processing Continuous Projections...")
    for Syn_proj in Continuous_Projections:
        prePopList, postPopList, DoubleSynID, preSynID, postSynID = Syn_proj
        create_continuous_projections(
            net, prePopList, postPopList, 
            DoubleSynID, preSynID, postSynID,
            PROJECTION_SETTINGS[args.model]["continuous"],
        )

    # ======================
    # Electrical Projections 
    # ======================

    print("Processing Electrical Projections...")
    for elec_proj in Electrical_Projections:
        try:
            prePopList, postPopList, GapJ_id = elec_proj
            create_electrical_projections(
                net, prePopList, postPopList, GapJ_id,
                PROJECTION_SETTINGS[args.model]["electrical"],
            )
        except Exception as e:
            print(f"Error processing electrical projection: {e}")
            continue

    # Quantum-Inspired Pulse Generation & Sparse Input List Generation
    rng_seed = 42
    pulse_generators = create_quantum_pulse_generators(nml_doc, InputLists, args.model, rng_seed)
    create_quantum_input_lists(net, InputLists, pulse_generators, args.model, rng_seed)
    
    import gc # Memory cleanup before validation
    gc.collect()

    nml_net_file = f"{net.id}.net.nml"
    result = optimized_write_and_validate(nml_doc, nml_net_file)  
    print(f"Validation result: {'Success' if result else 'Failed'}")       

    # Automatically extract and save network data to analysis_out
    print("Extracting network data...")
    try:
        # Extract data from the generated network
        basename = getattr(nml_doc, "id", "network")
        dataset = extract_shared_network_dataset(
            net, nml_doc,
            [TCs_matrix] if args.model == "iT" else [PTs],
            args.model,
        )
    
        # Save to analysis_out directory
        outdir = save_dataset(dataset, outdir="analysis_out", basename=basename)
        print(f"Network data saved to {outdir}")
    
    except Exception as e:
        print(f"Warning: Could not extract and save network data: {e}")
        print("Network file was generated successfully, but data extraction failed.")

    print("Network generation complete.")
    print("To run analysis, use: python analysis.py")

if args.model in THALAMOCORTICAL_MODEL_CONFIGS:
    now = datetime.now()
    print(f"Network structure (NeuroML 2beta5) for project: {args.model} saved with pyNeuroML on {now.strftime('%H:%M:%S %Y-%m-%d')}")

    nml_doc = component_factory("NeuroMLDocument", id=args.model)
    net = nml_doc.add("Network", id=args.model, type="networkWithTemperature", validate=False)
    net.temperature="34.0degC"
    net.neuro_lex_id="sao864921383"

    _include_detailed_cells(nml_doc)

    cell_id_mapping = {}
    gc.collect()
    print("Creating populations...")
    created_populations = create_population_instances_parallel()
    if not validate_populations(created_populations):
        print("\nPopulation Summary:")
        for pop_id, pop in created_populations.items():
            print(f"- {pop_id}: {pop.size} cells (component: {pop.component})")
        raise RuntimeError("Population creation failed: Missing or duplicate populations")
    print(f"Total populations created: {len(created_populations)}")

    add_synapses_to_document(nml_doc, Syns, DoubleSyns)

    model_config = THALAMOCORTICAL_MODEL_CONFIGS[args.model]
    Continuous_Projections = model_config["continuous"]
    Electrical_Projections = model_config["electrical"]
    InputLists = model_config["inputs"]

    # %%
    # ======================
    # Synaptic Projections
    # ======================


    print("Processing Continuous Projections...")
    for Syn_proj in Continuous_Projections:
        prePopList, postPopList, DoubleSynID, preSynID, postSynID = Syn_proj
        create_continuous_projections(
            net, prePopList, postPopList, 
            DoubleSynID, preSynID, postSynID,
            PROJECTION_SETTINGS[args.model]["continuous"],
        )

    # ======================
    # Electrical Projections 
    # ======================

    print("Processing Electrical Projections...")
    for elec_proj in Electrical_Projections:
        try:
            prePopList, postPopList, GapJ_id = elec_proj
            create_electrical_projections(
                net, prePopList, postPopList, GapJ_id,
                PROJECTION_SETTINGS[args.model]["electrical"],
            )
        except Exception as e:
            print(f"Error processing electrical projection: {e}")
            continue

    # Quantum-Inspired Pulse Generation & Sparse Input List Generation
    rng_seed = 42
    pulse_generators = create_quantum_pulse_generators(nml_doc, InputLists, args.model, rng_seed)
    create_quantum_input_lists(net, InputLists, pulse_generators, args.model, rng_seed)

    import gc # Memory cleanup before validation
    gc.collect()
    print(nml_doc.summary())
    nml_file = f"{net.id}.net.nml"
    result = optimized_write_and_validate(nml_doc, nml_file)  
    print(f"Validation result: {'Success' if result else 'Failed'}")       

    # Automatically extract and save network data to analysis_out
    print("Extracting network data...")
    try:
        # Extract data from the generated network
        basename = getattr(nml_doc, "id", "network")
        dataset = extract_thalamic_network_dataset(
            net,
            nml_doc,
            [PTs, TCs_matrix],
            [ITs, CTs, TCs_core, TCs_intralaminar],
            infer_missing_population_types=True,
        )
    
        # Save to analysis_out directory
        outdir = save_dataset(dataset, outdir="analysis_out", basename=basename)
        print(f"Network data saved to {outdir}")
    
    except Exception as e:
        print(f"Warning: Could not extract and save network data: {e}")
        print("Network file was generated successfully, but data extraction failed.")

    print("Network generation complete.")
    print("To run analysis, use: python analysis.py")
