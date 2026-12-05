#!/usr/bin/env python3
"""Generate regional NeuroML network models."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from neuroml import (
    BlockingPlasticSynapse,
    ContinuousConnectionInstanceW,
    ContinuousProjection,
    DoubleSynapse,
    ElectricalConnectionInstanceW,
    ElectricalProjection,
    ExpTwoSynapse,
    GapJunction,
    IncludeType,
    InputList,
    InputW,
    Instance,
    Location,
    Network,
    NeuroMLDocument,
    Population,
    Property,
    PulseGenerator,
    Region,
)
from pyneuroml.pynml import read_neuroml2_file, validate_neuroml2
import neuroml.writers as writers


from pynml.paths import (
    ANALYSIS_OUT_DIR as ANALYSIS_OUTPUT_DIR,
    CELL_FILES_DIR,
    CHANNEL_FILES_DIR,
    NET_FILES_DIR as NETWORK_OUTPUT_DIR,
    PROJECT_ROOT,
    SYNAPSE_FILES_DIR as SYNAPSE_OUTPUT_DIR,
)
from pynml.cells import (
    cluster_ct_cells,
    cluster_it_cells,
    cluster_pt_cells,
    get_actual_segment_count,
)
from pynml.network import (
    LAYER_POSITIONS,
    REGION_POSITIONS,
    extract_thalamic_network_dataset,
    sample_cell_location,
)


ALL_REGIONS = ("S1a", "S1b", "M1a", "M1b", "M2a", "M2b")
M1S1_REGIONS = ("M1a", "S1a", "S1b", "M1b")
S1B_M1B_REGIONS = ("S1b", "M1b")
M1B_M2B_REGIONS = ("M1b", "M2b")
M2A_M1A_REGIONS = ("M2a", "M1a")
M1A_S1A_REGIONS = ("M1a", "S1a")
INTER_REGION_IT_REGIONS = (
    ALL_REGIONS,
    S1B_M1B_REGIONS,
    M1B_M2B_REGIONS,
    M2A_M1A_REGIONS,
    M1A_S1A_REGIONS,
)


class RegionalModel(NamedTuple):
    network_id: str
    regions: tuple[str, ...]


REGIONAL_MODELS = {
    "M1a": RegionalModel("M1a", ("M1a",)),
    "M1b": RegionalModel("M1b", ("M1b",)),
    "M2a": RegionalModel("M2a", ("M2a",)),
    "M2b": RegionalModel("M2b", ("M2b",)),
    "S1a": RegionalModel("S1a", ("S1a",)),
    "S1b": RegionalModel("S1b", ("S1b",)),
    "M1": RegionalModel("M1a_M1b", ("M1a", "M1b")),
    "M2": RegionalModel("M2a_M2b", ("M2a", "M2b")),
    "S1": RegionalModel("S1a_S1b", ("S1a", "S1b")),
    "M2aM1a": RegionalModel("M2a_M1a", ("M2a", "M1a")),
    "M2aM1aS1a": RegionalModel("M2a_M1a_S1a", ("M2a", "M1a", "S1a")),
    "M1aS1a": RegionalModel("M1a_S1a", ("M1a", "S1a")),
    "S1bM1b": RegionalModel("S1b_M1b", ("S1b", "M1b")),
    "M1bM2b": RegionalModel("M1b_M2b", ("M1b", "M2b")),
    "S1bM1bM2b": RegionalModel("S1b_M1b_M2b", ("S1b", "M1b", "M2b")),
    "M1S1": RegionalModel("M1a_S1a_S1b_M1b", ("M1a", "S1a", "S1b", "M1b")),
    "M2M1": RegionalModel("M2a_M1a_M1b_M2b", ("M2a", "M1a", "M1b", "M2b")),
    "M2M1S1": RegionalModel(
        "M2a_M1a_S1a_S1b_M1b_M2b",
        ("M2a", "M1a", "S1a", "S1b", "M1b", "M2b"),
    ),
}


CONTINUOUS_RULES = (
    (ALL_REGIONS, "PTs", "ITs_PT_TCs", "AMPA_NMDA", False),
    (ALL_REGIONS, "ITs", "ITs_PTs_CTs", "GABA", False),
    (ALL_REGIONS, "CTs", "ITs_CTs", "GABA", False),
    (ALL_REGIONS, "CTs", "TCs_intra_matrix", "GABA", False),
    (ALL_REGIONS, "TCs_matrix", "ITs_TCs_intra_matrix_PTs", "AMPA_NMDA", False),
    (ALL_REGIONS, "TCs_intralaminar", "TCs_matrix", "GABA", False),
    (ALL_REGIONS, "TCs_intralaminar", "TCs_core", "GABA", False),
    (ALL_REGIONS, "TCs_core", "ITs_TCs_intra_core_PTs", "GABA", False),
    *(
        (rule_regions, "ITs", "ITs", "GABA", True)
        for rule_regions in INTER_REGION_IT_REGIONS
    ),
)

ELECTRICAL_RULES = (
    (ALL_REGIONS, "TCs_intra_matrix", False),
    (M1S1_REGIONS, "TCs_intra_core", False),
    (ALL_REGIONS, "PTs", False),
    (ALL_REGIONS, "CTs", False),
    (ALL_REGIONS, "ITs", False),
    *((rule_regions, "ITs", True) for rule_regions in INTER_REGION_IT_REGIONS),
)

INPUT_RULES = (
    (ALL_REGIONS, "ITs", "inh_PG", "GABA"),
    (ALL_REGIONS, "CTs", "inh_PG", "GABA"),
    (ALL_REGIONS, "TCs_matrix", "exc_PG", "AMPA_NMDA"),
    (ALL_REGIONS, "TCs_intralaminar", "inh_PG", "GABA"),
    (M1S1_REGIONS, "TCs_core", "inh_PG", "GABA"),
    (ALL_REGIONS, "PTs", "exc_PG", "AMPA_NMDA"),
)


def _population_tuple(cell_info):
    name = cell_info["original_name"]
    if "_TPC_L1_" in name:
        size = 5
    elif "_TPC_L4_" in name:
        size = 21
    else:
        size = {"L1": 5, "L4": 21, "L5": 25, "L6": 52, "L23": 36}.get(
            cell_info["layer"]
        )
    if size is None:
        raise ValueError(f"Unsupported layer {cell_info['layer']!r} in cell {name}")
    return name, size, 2


def _population_group(records, prefix):
    return [
        _population_tuple(record)
        for record in records
        if record["original_name"].startswith(f"{prefix}_")
    ]


def load_cell_groups():
    cell_files = sorted(CELL_FILES_DIR.glob("*.cell.nml"))
    if not cell_files:
        raise FileNotFoundError(f"No detailed cell models found in {CELL_FILES_DIR}")

    filenames = [path.name for path in cell_files]
    _, it_records = cluster_it_cells(filenames)
    _, pt_records = cluster_pt_cells(filenames)
    _, ct_records = cluster_ct_cells(filenames)

    it_b = (
        _population_group(it_records, "bAC217")
        + _population_group(it_records, "bIR215")
        + _population_group(it_records, "bNAC219")
    )
    it_c = (
        _population_group(it_records, "cACint209")
        + _population_group(it_records, "cIR216")
        + _population_group(it_records, "cNAC187")
    )
    it_d = _population_group(it_records, "dNAC222")
    pt_groups = [
        _population_group(pt_records, prefix)
        for prefix in ("cADpyr229", "cADpyr230", "cADpyr232", "cADpyr231")
    ]
    ct_b = _population_group(ct_records, "bSTUT213")
    ct_c = _population_group(ct_records, "cSTUT189")
    ct_d = _population_group(ct_records, "dSTUT214")
    tc_intra = [("TCRil", 200, 6), ("nRTil", 200, 6)]
    tc_matrix = [("TCR", 600, 6), ("TCRm", 400, 6), ("nRTm", 400, 6)]
    tc_core = [("nRT", 600, 6), ("TCRc", 400, 6), ("nRTc", 400, 6)]

    groups = {
        "ITs_b": it_b,
        "ITs_c": it_c,
        "ITs_d": it_d,
        "ITs": it_b + it_c + it_d,
        "PTs": sum(pt_groups, []),
        "CTs_bSTUT": ct_b,
        "CTs_cSTUT": ct_c,
        "CTs_dSTUT": ct_d,
        "CTs_b_d": ct_b + ct_d,
        "CTs": ct_b + ct_c + ct_d,
        "TCs_intralaminar": tc_intra,
        "TCs_matrix": tc_matrix,
        "TCs_core": tc_core,
        "TCs_intra_matrix": tc_intra + tc_matrix,
        "TCs_intra_core": tc_intra + tc_core,
        "ITs_b_d": it_b + it_d,
        "PTs_CTs": sum(pt_groups, []) + ct_b + ct_c + ct_d,
        "ITs_PT_TCs": it_b + it_c + it_d + sum(pt_groups, []) + tc_intra + tc_matrix,
        "ITs_CTs_TCs": it_b + it_c + it_d + ct_b + ct_c + ct_d + tc_intra + tc_matrix,
        "ITs_TCs_PT": it_b + it_c + it_d + tc_intra + tc_matrix + sum(pt_groups, []),
        "ITs_TCs_core_PT": it_b + it_c + it_d + tc_intra + tc_core + sum(pt_groups, []),
    }
    return cell_files, groups


def _is_thalamic(cell_id):
    return cell_id.startswith(("TCR", "nRT"))


def _layer_for_cell(cell_id):
    if cell_id.startswith(("TCRil", "nRTil")):
        return "TCs_intralaminar"
    if cell_id.startswith(("TCRm", "nRTm", "TCR")) and not cell_id.startswith("TCRc"):
        return "TCs_matrix"
    if cell_id.startswith(("nRT", "TCRc")):
        return "TCs_core"
    for layer in ("L1", "L23", "L4", "L5", "L6"):
        if layer in cell_id:
            return layer
    raise ValueError(f"Unable to determine layer for cell {cell_id}")


def _segment_id(cell_id, rng):
    max_segment = get_actual_segment_count(cell_id)
    if not _is_thalamic(cell_id):
        if rng.random() < 0.1:
            return 0
        return int(rng.integers(2, max(max_segment, 2) + 1))
    return int(rng.integers(0, max(max_segment, 0) + 1))


def _regional_pairs(rule_regions, selected_regions):
    selected = set(selected_regions)
    return [
        (pre_region, post_region)
        for pre_index, pre_region in enumerate(rule_regions)
        for post_index, post_region in enumerate(rule_regions)
        if abs(pre_index - post_index) <= 1
        and pre_region in selected
        and post_region in selected
    ]


def _available_cells(population_group, region_populations):
    available = region_populations.keys()
    return [cell for cell in population_group if cell[0] in available]


def _create_continuous_projections(net, selected_regions, groups, populations_by_region, synapses, rng):
    excitatory = {
        cell[0]
        for group_name in ("PTs", "TCs_matrix")
        for cell in groups.get(group_name, [])
    }
    inhibitory = {
        cell[0]
        for group_name in ("ITs", "CTs", "TCs_intralaminar", "TCs_core")
        for cell in groups.get(group_name, [])
    }
    group_map = dict(groups)
    group_map.update({
        "ITs_PT_TCs": groups["ITs"] + groups["PTs"] + groups["TCs_intralaminar"] + groups["TCs_matrix"],
        "ITs_PTs_CTs": groups["ITs"] + groups["PTs"] + groups["CTs"],
        "ITs_CTs": groups["ITs"] + groups["CTs"],
        "ITs_TCs_intra_matrix_PTs": (
            groups["ITs"]
            + groups["TCs_intralaminar"]
            + groups["TCs_matrix"]
            + groups["PTs"]
        ),
        "ITs_TCs_intra_core_PTs": (
            groups["ITs"]
            + groups["TCs_intralaminar"]
            + groups["TCs_core"]
            + groups["PTs"]
        ),
    })

    for rule_index, (
        rule_regions,
        pre_name,
        post_name,
        synapse_type,
        interregional_only,
    ) in enumerate(CONTINUOUS_RULES):
        post_group = group_map[post_name]
        if not group_map[pre_name] or not post_group:
            continue
        double_synapse, pre_synapse, post_synapse = synapses[synapse_type]
        for pre_region, post_region in _regional_pairs(rule_regions, selected_regions):
            is_interregional = pre_region != post_region
            if is_interregional != interregional_only:
                continue
            pre_cells = _available_cells(group_map[pre_name], populations_by_region[pre_region])
            post_cells = _available_cells(post_group, populations_by_region[post_region])
            if not pre_cells or not post_cells:
                continue
            pre_samples = [
                pre_cells[index]
                for index in rng.choice(
                    len(pre_cells), size=min(len(pre_cells), 15), replace=False
                )
            ]
            post_samples = [
                post_cells[index]
                for index in rng.choice(
                    len(post_cells), size=min(len(post_cells), 15), replace=False
                )
            ]
            for pre_cell, post_cell in itertools.product(pre_samples, post_samples):
                pre_id, pre_size, _ = pre_cell
                post_id, post_size, _ = post_cell
                pre_exc, post_exc = pre_id in excitatory, post_id in excitatory
                pre_inh, post_inh = pre_id in inhibitory, post_id in inhibitory
                if pre_exc and post_exc:
                    probability = max(0.95, np.sqrt(200 / (pre_size * post_size)))
                elif pre_exc and post_inh:
                    probability = max(0.5, np.sqrt(200 / (pre_size * post_size)))
                elif pre_inh and post_exc:
                    probability = max(0.5, np.sqrt(200 / (pre_size * post_size)))
                elif pre_inh and post_inh:
                    probability = max(0.05, np.sqrt(200 / (pre_size * post_size)))
                else:
                    probability = min(0.6, np.sqrt(200 / (pre_size * post_size)))
                count = max(1, int(min(pre_size, post_size, 100) * probability))
                projection = ContinuousProjection(
                    id=f"{pre_region}_{pre_id}_{post_region}_{post_id}_{double_synapse.id}_{rule_index}",
                    presynaptic_population=f"{pre_region}_{pre_id}",
                    postsynaptic_population=f"{post_region}_{post_id}",
                )
                connections = []
                for index in range(count):
                    pre_index = int(rng.integers(pre_size))
                    post_index = int(rng.integers(post_size))
                    connections.append(
                        ContinuousConnectionInstanceW(
                            id=index,
                            pre_cell=f"../{pre_region}_{pre_id}/{pre_index}/{pre_id}",
                            post_cell=f"../{post_region}_{post_id}/{post_index}/{post_id}",
                            pre_component=pre_synapse.id,
                            post_component=post_synapse.id,
                            weight=float(rng.uniform(2, 3)),
                            pre_segment=str(_segment_id(pre_id, rng)),
                            post_segment=str(_segment_id(post_id, rng)),
                            pre_fraction_along=float(rng.random()),
                            post_fraction_along=float(rng.random()),
                        )
                    )
                projection.continuous_connection_instance_ws.extend(connections)
                net.continuous_projections.append(projection)


def _create_electrical_projections(net, selected_regions, groups, populations_by_region, rng):
    excitatory = {
        cell[0]
        for group_name in ("PTs", "TCs_matrix")
        for cell in groups.get(group_name, [])
    }
    inhibitory = {
        cell[0]
        for group_name in ("ITs", "CTs", "TCs_intralaminar", "TCs_core")
        for cell in groups.get(group_name, [])
    }
    group_map = dict(groups)
    for rule_index, (rule_regions, group_name, interregional_only) in enumerate(
        ELECTRICAL_RULES
    ):
        for pre_region, post_region in _regional_pairs(rule_regions, selected_regions):
            is_interregional = pre_region != post_region
            if is_interregional != interregional_only:
                continue
            pre_cells = _available_cells(group_map[group_name], populations_by_region[pre_region])
            post_cells = _available_cells(group_map[group_name], populations_by_region[post_region])
            for pre_cell, post_cell in itertools.product(pre_cells, post_cells):
                pre_id, pre_size, _ = pre_cell
                post_id, post_size, _ = post_cell
                if pre_id != post_id:
                    continue
                if _is_thalamic(pre_id):
                    probability = min(0.1, np.sqrt(20 / (pre_size * post_size)))
                elif pre_id in excitatory and post_id in excitatory:
                    probability = min(0.1, np.sqrt(80 / (pre_size * post_size)))
                elif pre_id in inhibitory and post_id in inhibitory:
                    probability = min(0.1, np.sqrt(5 / (pre_size * post_size)))
                else:
                    probability = 0
                count = min(int(pre_size * post_size * probability), 1000)
                if count <= 0:
                    continue
                projection = ElectricalProjection(
                    id=f"{pre_region}_{pre_id}_GapJ_{post_region}_{post_id}_{rule_index}",
                    presynaptic_population=f"{pre_region}_{pre_id}",
                    postsynaptic_population=f"{post_region}_{post_id}",
                )
                connections = []
                for index in range(count):
                    pre_index = int(rng.integers(pre_size))
                    post_index = int(rng.integers(post_size))
                    connections.append(
                        ElectricalConnectionInstanceW(
                            id=index,
                            pre_cell=f"../{pre_region}_{pre_id}/{pre_index}/{pre_id}",
                            post_cell=f"../{post_region}_{post_id}/{post_index}/{post_id}",
                            pre_segment=str(_segment_id(pre_id, rng)),
                            post_segment=str(_segment_id(post_id, rng)),
                            pre_fraction_along=float(rng.random()),
                            post_fraction_along=float(rng.random()),
                            synapse="GapJ",
                            weight=float(rng.uniform(0.2, 0.6)),
                        )
                    )
                projection.electrical_connection_instance_ws.extend(connections)
                net.electrical_projections.append(projection)


def _create_inputs(net, nml_doc, selected_regions, groups, populations_by_region, rng):
    excitatory = {
        cell[0]
        for group_name in ("PTs", "TCs_matrix")
        for cell in groups.get(group_name, [])
    }
    inhibitory = {
        cell[0]
        for group_name in ("ITs", "CTs", "TCs_intralaminar", "TCs_core")
        for cell in groups.get(group_name, [])
    }
    group_map = dict(groups)
    seen_inputs = set()
    pulse_generator_ids = set()
    for rule_regions, group_name, requested_pg, destination in INPUT_RULES:
        for region_id in rule_regions:
            if region_id not in selected_regions:
                continue
            for cell_id, pop_size, _ in _available_cells(
                group_map[group_name], populations_by_region[region_id]
            ):
                if cell_id in excitatory:
                    pg_type = "exc_PG"
                    amplitude = 0.03 + 0.01 * rng.random()
                    ratio = 0.6 if requested_pg == "exc_PG" else 0.4
                elif cell_id in inhibitory:
                    pg_type = "inh_PG"
                    amplitude = 0.02 + 0.02 * rng.random()
                    ratio = 0.6 if requested_pg == "exc_PG" else 0.4
                else:
                    continue
                pg_id = f"{pg_type}_{region_id}_{cell_id}"
                input_key = (pg_id, destination)
                if input_key in seen_inputs:
                    continue
                seen_inputs.add(input_key)
                if pg_id not in pulse_generator_ids:
                    nml_doc.pulse_generators.append(
                        PulseGenerator(
                            id=pg_id,
                            delay="0.0s",
                            duration="20.0s",
                            amplitude=f"{amplitude:.3f} nA",
                        )
                    )
                    pulse_generator_ids.add(pg_id)
                input_list = InputList(
                    id=f"input_{pg_id}_{destination}",
                    component=pg_id,
                    populations=f"{region_id}_{cell_id}",
                )
                count = max(1, int(pop_size * ratio * 0.3))
                cell_indices = rng.choice(pop_size, size=count, replace=False)
                for index, cell_index in enumerate(cell_indices):
                    input_list.input.append(
                        InputW(
                            id=index,
                            target=f"../{region_id}_{cell_id}/{int(cell_index)}/{cell_id}",
                            segment_id=_segment_id(cell_id, rng),
                            fraction_along=f"{rng.random():.2f}",
                            destination=destination,
                        )
                    )
                net.input_lists.append(input_list)


def _make_synapses(nml_doc):
    synapses = {
        "AMPA": ExpTwoSynapse(
            id="AMPA", gbase="0.367879nS", erev="0mV", tau_decay="2ms", tau_rise="1ms"
        ),
        "NMDA": BlockingPlasticSynapse(
            id="NMDA", gbase="0.8nS", erev="0mV", tau_decay="13.3ms", tau_rise="1ms"
        ),
        "GABAa": ExpTwoSynapse(
            id="GABAa", gbase="0.057nS", erev="-75mV", tau_decay="39ms", tau_rise="8ms"
        ),
        "GABAb": ExpTwoSynapse(
            id="GABAb", gbase="0.0169139nS", erev="-81mV", tau_decay="200ms", tau_rise="180ms"
        ),
        "GapJ": GapJunction(id="GapJ", conductance="3nS"),
    }
    for synapse in synapses.values():
        nml_doc.add(synapse)
        synapse_doc = NeuroMLDocument(id=f"{synapse.id}_doc")
        synapse_doc.add(synapse)
        writers.NeuroMLWriter.write(
            synapse_doc,
            str(SYNAPSE_OUTPUT_DIR / f"Syn_{synapse.id}.synapse.nml"),
        )

    double_synapses = {}
    for name, first, second, first_path, second_path in (
        ("AMPA_NMDA", "AMPA", "NMDA", "./AMPA", "./NMDA"),
        ("GABA", "GABAa", "GABAb", "./GABAa", "./GABAb"),
    ):
        double_synapse = DoubleSynapse(
            id=name,
            synapse1=first,
            synapse2=second,
            synapse1_path=first_path,
            synapse2_path=second_path,
        )
        nml_doc.add(double_synapse)
        double_synapses[name] = (
            double_synapse,
            synapses[first],
            synapses[second],
        )
        double_synapse_doc = NeuroMLDocument(id=f"{name}_doc")
        double_synapse_doc.add(synapses[first])
        double_synapse_doc.add(synapses[second])
        writers.NeuroMLWriter.write(
            double_synapse_doc,
            str(SYNAPSE_OUTPUT_DIR / f"Syn_{name}.synapse.nml"),
        )
    return double_synapses


def _save_analysis(net, nml_doc, groups, basename):
    dataset = extract_thalamic_network_dataset(
        net,
        nml_doc,
        [groups["PTs"], groups["TCs_matrix"]],
        [
            groups["ITs"],
            groups["CTs"],
            groups["TCs_core"],
            groups["TCs_intralaminar"],
        ],
        infer_missing_population_types=True,
    )
    output_dir = ANALYSIS_OUTPUT_DIR / basename
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset["pops_df"].to_csv(output_dir / f"{basename}_populations.csv")
    dataset["pop_stats_df"].to_csv(output_dir / f"{basename}_population_stats.csv")
    with (output_dir / f"{basename}_summary.json").open("w") as output_file:
        json.dump(dataset["summary"], output_file, indent=2)
    with (output_dir / f"{basename}_summary.txt").open("w") as output_file:
        output_file.write(nml_doc.summary())


def generate_model(model_name, cell_files, groups):
    model = REGIONAL_MODELS[model_name]
    rng = np.random.default_rng(42)
    channel_files = sorted(CHANNEL_FILES_DIR.glob("*.nml"))
    if not channel_files:
        raise FileNotFoundError(f"No channel models found in {CHANNEL_FILES_DIR}")

    nml_doc = NeuroMLDocument(id=model.network_id)
    net = Network(
        id=model.network_id,
        type="networkWithTemperature",
        regions=[Region(id=region_id) for region_id in model.regions],
    )
    net.temperature = "34.0degC"
    net.neuro_lex_id = "sao864921383"
    nml_doc.networks.append(net)

    NETWORK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SYNAPSE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for cell_file in cell_files:
        cell_doc = read_neuroml2_file(str(cell_file))
        if not cell_doc.cells:
            raise ValueError(f"No cell model found in {cell_file}")
        nml_doc.add(
            IncludeType,
            href=os.path.relpath(cell_file, NETWORK_OUTPUT_DIR),
        )
    for channel_file in channel_files:
        nml_doc.add(
            IncludeType,
            href=os.path.relpath(channel_file, NETWORK_OUTPUT_DIR),
        )

    populations_by_region = {}
    for region_id in model.regions:
        region_groups = (
            groups["TCs_intralaminar"]
            + groups["TCs_matrix"]
            + groups["ITs"]
            + groups["PTs"]
            + groups["CTs"]
        )
        if not region_id.startswith("M2"):
            region_groups += groups["TCs_core"]
        populations_by_region[region_id] = {}
        for cell_id, size, axons in region_groups:
            layer = _layer_for_cell(cell_id)
            population = Population(
                id=f"{region_id}_{cell_id}",
                component=cell_id,
                type="populationList",
                size=size,
            )
            population.add(Property, tag="color", value=f"{rng.random():.3f} 0.5 0.7")
            population.add(Property, tag="space", value=f"{region_id}_{layer}")
            population.instances.extend(
                Instance(
                    id=index,
                    location=Location(
                        x=f"{x}",
                        y=f"{y}",
                        z=f"{z}",
                    ),
                )
                for index in range(size)
                for x, y, z in (sample_cell_location(cell_id, layer, region_id=region_id, rng=rng),)
            )
            net.populations.append(population)
            populations_by_region[region_id][cell_id] = (cell_id, size, axons)

    synapses = _make_synapses(nml_doc)
    _create_continuous_projections(
        net, model.regions, groups, populations_by_region, synapses, rng
    )
    _create_electrical_projections(
        net, model.regions, groups, populations_by_region, rng
    )
    _create_inputs(net, nml_doc, model.regions, groups, populations_by_region, rng)

    output_path = NETWORK_OUTPUT_DIR / f"{model.network_id}.net.nml"
    writers.NeuroMLWriter.write(nml_doc, str(output_path))
    validation = validate_neuroml2(str(output_path), max_memory="16G")
    if isinstance(validation, tuple):
        is_valid, validation_message = validation
        if not is_valid:
            raise RuntimeError(
                f"NeuroML validation failed for {output_path}: {validation_message}"
            )
    elif validation is not True:
        raise RuntimeError(f"NeuroML validation failed for {output_path}: {validation}")
    _save_analysis(net, nml_doc, groups, model.network_id)
    print(f"Generated and validated {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate regional NeuroML network models")
    model_options = parser.add_mutually_exclusive_group(required=True)
    model_options.add_argument("--model", choices=tuple(REGIONAL_MODELS))
    model_options.add_argument(
        "--all",
        action="store_true",
        help="Generate every configured regional model",
    )
    args = parser.parse_args()

    cell_files, groups = load_cell_groups()
    if args.all:
        model_names = tuple(REGIONAL_MODELS)
    elif args.model is not None:
        model_names = (args.model,)
    else:
        parser.error("Select a model with --model or generate all models with --all")
    for model_name in model_names:
        generate_model(model_name, cell_files, groups)


if __name__ == "__main__":
    main()
