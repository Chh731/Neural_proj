"""Shared network statistics extraction."""

from collections import defaultdict
import logging

import pandas as pd


def extract_network_dataset(net, nml_doc, excitatory_population_groups, region):
    """
    Extract network statistics.

    Definitions:
      - cont_* : continuous synaptic contacts (counts of ContinuousConnectionInstanceWs)
         - EE, EI, IE, II : global counts where pre_type -> post_type (Exc/Inh)
         - cont_syn_exc_total : synaptic contacts whose presynaptic population is excitatory (EE + EI)
         - cont_syn_inh_total : synaptic contacts whose presynaptic population is inhibitory (IE + II)
         - per-population fields:
             * cont_out / cont_in : total synaptic contacts outgoing/incoming for that population
             * cont_exc_out / cont_inh_out : outgoing contacts where the presynaptic population is excitatory/inhibitory
             * cont_exc_in / cont_inh_in : incoming contacts originating from excitatory/inhibitory presynaptic populations
         - densities: cont_*_density = cont_count / pop_size

      - elec_* : electrical connections (counts of ElectricalConnectionInstanceWs)
         - elec_EE, elec_II : global counts (only same-type for electrical)
         - elec_exc_total, elec_inh_total : totals for excitatory/inhibitory electrical
         - per-population fields:
             * elec_out / elec_in : total electrical outgoing/incoming for that population
             * elec_exc_out / elec_inh_out, elec_exc_in / elec_inh_in similarly if desired

      - overall_* : combine synaptic presynaptic-type totals and electrical totals:
         - overall_exc_connections = cont_syn_exc_total + elec_exc_total
         - overall_inh_connections = cont_syn_inh_total + elec_inh_total

    Returns:
      dict with keys: pops_df, pop_stats_df, summary
    """

    exc_set = {population[0] for group in excitatory_population_groups for population in group}

    # build populations table
    pops = []
    for pop in getattr(net, "populations", []):
        comp = getattr(pop, "component", None)
        size = int(getattr(pop, "size", 0) or 0)
        typ = "exc" if comp in exc_set else "inh"
        pops.append({
            "pop_id": pop.id,
            "component": comp,
            "region": region,  # all populations are in this region
            "size": size,
            "type": typ
        })
    pops_df = pd.DataFrame(pops).set_index("pop_id")

    # prepare per-pop containers
    cont_stats = defaultdict(lambda: {"out":0,"in":0,"exc_out":0,"inh_out":0,"exc_in":0,"inh_in":0})
    elec_stats = defaultdict(lambda: {"out":0,"in":0,"exc_out":0,"inh_out":0,"exc_in":0,"inh_in":0})

    # global synaptic totals by pre/post type
    EE = EI = IE = II = 0

    # continuous synaptic projections
    for proj in getattr(net, "continuous_projections", []) or []:
        pre_pop = getattr(proj, "presynaptic_population", None)
        post_pop = getattr(proj, "postsynaptic_population", None)
        instances = getattr(proj, "continuous_connection_instance_ws", []) or []
        nconn = len(instances)
        if nconn == 0:
            continue

        # pre_typ = pops_df.loc[pre_pop]["type"] if pre_pop in pops_df.index else "unknown"
        # post_typ = pops_df.loc[post_pop]["type"] if post_pop in pops_df.index else "unknown"
        pre_typ = pops_df.loc[pre_pop]["type"] 
        post_typ = pops_df.loc[post_pop]["type"] 
        # accumulate per-pop totals
        cont_stats[pre_pop]["out"] += nconn
        cont_stats[post_pop]["in"] += nconn

        # outgoing broken down by presynaptic population type
        if pre_typ == "exc":
            cont_stats[pre_pop]["exc_out"] += nconn
        elif pre_typ == "inh":
            cont_stats[pre_pop]["inh_out"] += nconn

        # incoming broken down by presynaptic population type (i.e., whether source was exc/inh)
        if pre_typ == "exc":
            cont_stats[post_pop]["exc_in"] += nconn
        elif pre_typ == "inh":
            cont_stats[post_pop]["inh_in"] += nconn

        # global category counts (pre -> post)
        if pre_typ == "exc" and post_typ == "exc":
            EE += nconn
        elif pre_typ == "exc" and post_typ == "inh":
            EI += nconn
        elif pre_typ == "inh" and post_typ == "exc":
            IE += nconn
        elif pre_typ == "inh" and post_typ == "inh":
            II += nconn

    # electrical projections (gap junctions)
    elec_EE = elec_II = 0
    for proj in getattr(net, "electrical_projections", []) or []:
        pre_pop = getattr(proj, "presynaptic_population", None)
        post_pop = getattr(proj, "postsynaptic_population", None)
        instances = getattr(proj, "electrical_connection_instance_ws", []) or []
        nconn = len(instances)
        if nconn == 0:
            continue

        # pre_typ = pops_df.loc[pre_pop]["type"] if pre_pop in pops_df.index else "unknown"
        # post_typ = pops_df.loc[post_pop]["type"] if post_pop in pops_df.index else "unknown"
        pre_typ = pops_df.loc[pre_pop]["type"] 
        post_typ = pops_df.loc[post_pop]["type"] 
        elec_stats[pre_pop]["out"] += nconn
        elec_stats[post_pop]["in"] += nconn

        # mark as exc/inh electrical based on the populations involved (should be same-type)
        if pre_typ == "exc" and post_typ == "exc":
            elec_EE += nconn
            elec_stats[pre_pop]["exc_out"] += nconn
            elec_stats[post_pop]["exc_in"] += nconn
        elif pre_typ == "inh" and post_typ == "inh":
            elec_II += nconn
            elec_stats[pre_pop]["inh_out"] += nconn
            elec_stats[post_pop]["inh_in"] += nconn

    # inputs and pulse generators
    input_lists = getattr(net, "input_lists", []) or []
    total_inputs = 0
    exc_inputs = 0
    inh_inputs = 0
    input_per_pop_exc = defaultdict(int)
    input_per_pop_inh = defaultdict(int)
    for il in input_lists:
        comp = getattr(il, "component", "")
        is_inh = comp.startswith("inh")
        inputs = getattr(il, "input", []) or []
        n = len(inputs)
        total_inputs += n
        target_pop = getattr(il, "populations", None) or getattr(il, "populations", "")
        if is_inh:
            inh_inputs += n
            input_per_pop_inh[target_pop] += n
        else:
            exc_inputs += n
            input_per_pop_exc[target_pop] += n
        target_pop = getattr(il, "populations", None) or getattr(il, "populations", "")

    # pulse generators in document
    pg_list = getattr(nml_doc, "pulse_generators", []) or []
    exc_pgs = sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("exc"))
    inh_pgs = sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("inh"))

    # build population-level rows (including detailed cont/elec breakdowns)
    rows = []
    for pid, r in pops_df.iterrows():
        cont_out = cont_stats[pid]["out"]
        cont_in = cont_stats[pid]["in"]
        cont_exc_out = cont_stats[pid]["exc_out"]
        cont_inh_out = cont_stats[pid]["inh_out"]
        cont_exc_in = cont_stats[pid]["exc_in"]
        cont_inh_in = cont_stats[pid]["inh_in"]

        elec_out = elec_stats[pid]["out"]
        elec_in = elec_stats[pid]["in"]
        elec_exc_out = elec_stats[pid]["exc_out"]
        elec_inh_out = elec_stats[pid]["inh_out"]
        elec_exc_in = elec_stats[pid]["exc_in"]
        elec_inh_in = elec_stats[pid]["inh_in"]

        total_out = cont_out + elec_out
        total_in = cont_in + elec_in
        exc_inputs_pop = input_per_pop_exc.get(pid, 0)
        inh_inputs_pop = input_per_pop_inh.get(pid, 0)
        inputs = exc_inputs_pop + inh_inputs_pop
        size = max(1, int(r["size"]))

        rows.append({
            "pop_id": pid,
            "component": r["component"],
            "region": region,  # r["region"],
            "type": r["type"],
            "size": size,
            # synaptic breakdown
            "cont_out": cont_out,
            "cont_in": cont_in,
            "cont_exc_out": cont_exc_out,
            "cont_inh_out": cont_inh_out,
            "cont_exc_in": cont_exc_in,
            "cont_inh_in": cont_inh_in,
            # electrical breakdown
            "elec_out": elec_out,
            "elec_in": elec_in,
            "elec_exc_out": elec_exc_out,
            "elec_inh_out": elec_inh_out,
            "elec_exc_in": elec_exc_in,
            "elec_inh_in": elec_inh_in,
            # totals / inputs
            "total_out": total_out,
            "total_in": total_in,
            "inputs": inputs,
            "exc_inputs": exc_inputs_pop,
            "inh_inputs": inh_inputs_pop,
            # densities (per neuron)
            "cont_out_density": cont_out/size,
            "cont_in_density": cont_in/size,
            "elec_out_density": elec_out/size,
            "elec_in_density": elec_in/size,
            "input_density": inputs/size,
            "exc_input_density": (exc_inputs_pop/size),
            "inh_input_density": (inh_inputs_pop/size)
        })

    pop_stats_df = pd.DataFrame(rows).set_index("pop_id")

    # aggregate summaries and percentages
    total_syn_contacts = EE + EI + IE + II
    total_elec = elec_EE + elec_II
    cont_syn_exc_total = EE + EI     # presynaptic excitatory synaptic contacts
    cont_syn_inh_total = IE + II     # presynaptic inhibitory synaptic contacts
    elec_exc_total = elec_EE
    elec_inh_total = elec_II

    overall_exc_connections = cont_syn_exc_total + elec_exc_total
    overall_inh_connections = cont_syn_inh_total + elec_inh_total
    # percentages for synaptic categories if totals non-zero
    def pct(x, tot):
        return (100.0 * x / tot) if tot else 0.0

    summary = {
        "population_counts": {
            "total_populations": len(pops_df),
            "exc_populations": int((pops_df.type=="exc").sum()),
            "inh_populations": int((pops_df.type=="inh").sum())
        },
        "cell_counts": {
            "total_cells": int(pops_df['size'].sum()) if "size" in pops_df.columns else 0,
            "exc_cells": int(pops_df[pops_df.type=="exc"]["size"].sum()) if "size" in pops_df.columns and (pops_df.type=="exc").any() else 0,
            "inh_cells": int(pops_df[pops_df.type=="inh"]["size"].sum()) if "size" in pops_df.columns and (pops_df.type=="inh").any() else 0
        },
        "synaptic_connections": {
            "EE": int(EE), "EI": int(EI), "IE": int(IE), "II": int(II),
            "total_syn_contacts": int(total_syn_contacts),
            "pct_EE": pct(EE, total_syn_contacts),
            "pct_EI": pct(EI, total_syn_contacts),
            "pct_IE": pct(IE, total_syn_contacts),
            "pct_II": pct(II, total_syn_contacts),
            "cont_syn_exc_total": int(cont_syn_exc_total),
            "cont_syn_inh_total": int(cont_syn_inh_total),
            "pct_cont_syn_exc": pct(cont_syn_exc_total, total_syn_contacts),
            "pct_cont_syn_inh": pct(cont_syn_inh_total, total_syn_contacts)
        },
        "electrical_connections": {
            "EE": int(elec_EE), "II": int(elec_II),
            "total_electrical": int(total_elec),
            "pct_elec_EE": pct(elec_EE, total_elec),
            "pct_elec_II": pct(elec_II, total_elec)
        },
        "overall_connections": {
            "overall_exc_connections": int(overall_exc_connections),
            "overall_inh_connections": int(overall_inh_connections),
            "total_all_connections": int(overall_exc_connections + overall_inh_connections),
            "pct_overall_exc": pct(overall_exc_connections, overall_exc_connections + overall_inh_connections),
            "pct_overall_inh": pct(overall_inh_connections, overall_exc_connections + overall_inh_connections)
        },
        "pulse_generators": {"exc": exc_pgs, "inh": inh_pgs},
        "inputs": {"total": total_inputs, "exc": int(exc_inputs), "inh": int(inh_inputs)},
        "per_population_table": pop_stats_df.to_dict(orient="index")
    }

    dataset = {
        "pops_df": pops_df,
        "pop_stats_df": pop_stats_df,
        "summary": summary
    }
    return dataset


def extract_thalamic_network_dataset(
    net,
    nml_doc,
    excitatory_population_groups,
    inhibitory_population_groups,
    infer_missing_population_types=False,
    component_from_population_id=False,
):
    """
    Extract network statistics.

    Definitions:
      - cont_* : continuous synaptic contacts (counts of ContinuousConnectionInstanceWs)
         - EE, EI, IE, II : global counts where pre_type -> post_type (Exc/Inh)
         - cont_syn_exc_total : synaptic contacts whose presynaptic population is excitatory (EE + EI)
         - cont_syn_inh_total : synaptic contacts whose presynaptic population is inhibitory (IE + II)
         - per-population fields:
             * cont_out / cont_in : total synaptic contacts outgoing/incoming for that population
             * cont_exc_out / cont_inh_out : outgoing contacts where the presynaptic population is excitatory/inhibitory
             * cont_exc_in / cont_inh_in : incoming contacts originating from excitatory/inhibitory presynaptic populations
         - densities: cont_*_density = cont_count / pop_size

      - elec_* : electrical connections (counts of ElectricalConnectionInstanceWs)
         - elec_EE, elec_II : global counts (only same-type for electrical)
         - elec_exc_total, elec_inh_total : totals for excitatory/inhibitory electrical
         - per-population fields:
             * elec_out / elec_in : total electrical outgoing/incoming for that population
             * elec_exc_out / elec_inh_out, elec_exc_in / elec_inh_in similarly if desired

      - overall_* : combine synaptic presynaptic-type totals and electrical totals:
         - overall_exc_connections = cont_syn_exc_total + elec_exc_total
         - overall_inh_connections = cont_syn_inh_total + elec_inh_total

    Returns:
      dict with keys: pops_df, pop_stats_df, summary
    """

    exc_set = {population[0] for group in excitatory_population_groups for population in group}
    inh_set = {population[0] for group in inhibitory_population_groups for population in group}

    # build populations table
    pops = []
    for pop in getattr(net, "populations", []):
        comp = getattr(pop, "component", None)
        try:
            size = int(getattr(pop, "size", 0) or 0)
        except (ValueError, TypeError):
            size = 0

        if comp in exc_set:
            typ = "exc"
        elif comp in inh_set:
            typ = "inh"
        else:
            typ = "unknown"

        component = pop.id if component_from_population_id else comp
        pops.append({
            "pop_id": pop.id,
            "component": component,
            "region": net.id,
            "size": size,
            "type": typ
        })
    pops_df = pd.DataFrame(pops).set_index("pop_id") 
    def _get_type(pop_id):
        if pop_id in pops_df.index:
            return pops_df.at[pop_id, "type"]
        if infer_missing_population_types:
            if "nRT" in pop_id:
                return "inh"
            if "TCR" in pop_id:
                return "exc"
        logging.warning(f"Population not found in pops_df: {pop_id}")
        return "unknown"

    # prepare per-pop containers
    cont_stats = defaultdict(lambda: {"out":0,"in":0,"exc_out":0,"inh_out":0,"exc_in":0,"inh_in":0})
    elec_stats = defaultdict(lambda: {"out":0,"in":0,"exc_out":0,"inh_out":0,"exc_in":0,"inh_in":0})

    # global synaptic totals by pre/post type
    EE = EI = IE = II = 0

    # continuous synaptic projections
    for proj in getattr(net, "continuous_projections", []) or []:
        pre_pop = getattr(proj, "presynaptic_population", None)
        post_pop = getattr(proj, "postsynaptic_population", None)
        instances = getattr(proj, "continuous_connection_instance_ws", []) or []
        nconn = len(instances)
        if nconn == 0:
            continue

        # pre_typ = pops_df.loc[pre_pop]["type"] 
        # post_typ = pops_df.loc[post_pop]["type"] 
        pre_typ = _get_type(pre_pop)
        post_typ = _get_type(post_pop)
        # accumulate per-pop totals regardless of type (but only if populations exist)
        if pre_pop in pops_df.index:
            cont_stats[pre_pop]["out"] += nconn
            if pre_typ == "exc":
                cont_stats[pre_pop]["exc_out"] += nconn
            elif pre_typ == "inh":
                cont_stats[pre_pop]["inh_out"] += nconn
        if post_pop in pops_df.index:
            cont_stats[post_pop]["in"] += nconn
            if pre_typ == "exc":
                cont_stats[post_pop]["exc_in"] += nconn
            elif pre_typ == "inh":
                cont_stats[post_pop]["inh_in"] += nconn
        # # accumulate per-pop totals
        # cont_stats[pre_pop]["out"] += nconn
        # cont_stats[post_pop]["in"] += nconn
        # global category counts only for known exc/inh
        if pre_typ in ("exc","inh") and post_typ in ("exc","inh"):
            if pre_typ == "exc" and post_typ == "exc":
                EE += nconn
            elif pre_typ == "exc" and post_typ == "inh":
                EI += nconn
            elif pre_typ == "inh" and post_typ == "exc":
                IE += nconn
            elif pre_typ == "inh" and post_typ == "inh":
                II += nconn
        else:
            logging.debug(f"Skipped global categorization for projection {getattr(proj,'id',None)} (pre={pre_pop}:{pre_typ}, post={post_pop}:{post_typ})")

        # # outgoing broken down by presynaptic population type
        # if pre_typ == "exc":
        #     cont_stats[pre_pop]["exc_out"] += nconn
        # elif pre_typ == "inh":
        #     cont_stats[pre_pop]["inh_out"] += nconn

        # # incoming broken down by presynaptic population type (i.e., whether source was exc/inh)
        # if pre_typ == "exc":
        #     cont_stats[post_pop]["exc_in"] += nconn
        # elif pre_typ == "inh":
        #     cont_stats[post_pop]["inh_in"] += nconn

        # # global category counts (pre -> post)
        # if pre_typ == "exc" and post_typ == "exc":
        #     EE += nconn
        # elif pre_typ == "exc" and post_typ == "inh":
        #     EI += nconn
        # elif pre_typ == "inh" and post_typ == "exc":
        #     IE += nconn
        # elif pre_typ == "inh" and post_typ == "inh":
        #     II += nconn

    # electrical projections (gap junctions)
    elec_EE = elec_II = 0
    for proj in getattr(net, "electrical_projections", []) or []:
        pre_pop = getattr(proj, "presynaptic_population", None)
        post_pop = getattr(proj, "postsynaptic_population", None)
        instances = getattr(proj, "electrical_connection_instance_ws", []) or []
        nconn = len(instances)
        if nconn == 0:
            continue

        pre_typ = _get_type(pre_pop)
        post_typ = _get_type(post_pop)

        if pre_pop in pops_df.index:
            elec_stats[pre_pop]["out"] += nconn
        if post_pop in pops_df.index:
            elec_stats[post_pop]["in"] += nconn

        if pre_typ == "exc" and post_typ == "exc":
            elec_EE += nconn
            if pre_pop in pops_df.index: elec_stats[pre_pop]["exc_out"] += nconn
            if post_pop in pops_df.index: elec_stats[post_pop]["exc_in"] += nconn
        elif pre_typ == "inh" and post_typ == "inh":
            elec_II += nconn
            if pre_pop in pops_df.index: elec_stats[pre_pop]["inh_out"] += nconn
            if post_pop in pops_df.index: elec_stats[post_pop]["inh_in"] += nconn
        else:
            logging.debug(f"Electrical proj with unknown types: {getattr(proj,'id',None)}")
        # pre_typ = pops_df.loc[pre_pop]["type"] 
        # post_typ = pops_df.loc[post_pop]["type"] 
        # elec_stats[pre_pop]["out"] += nconn
        # elec_stats[post_pop]["in"] += nconn

        # # mark as exc/inh electrical based on the populations involved (should be same-type)
        # if pre_typ == "exc" and post_typ == "exc":
        #     elec_EE += nconn
        #     elec_stats[pre_pop]["exc_out"] += nconn
        #     elec_stats[post_pop]["exc_in"] += nconn
        # elif pre_typ == "inh" and post_typ == "inh":
        #     elec_II += nconn
        #     elec_stats[pre_pop]["inh_out"] += nconn
        #     elec_stats[post_pop]["inh_in"] += nconn

    # inputs and pulse generators
    input_lists = getattr(net, "input_lists", []) or []
    total_inputs = 0
    exc_inputs = 0
    inh_inputs = 0
    input_per_pop_exc = defaultdict(int)
    input_per_pop_inh = defaultdict(int)
    for il in input_lists:
        comp = getattr(il, "component", "")
        is_inh = comp.startswith("inh")
        inputs = getattr(il, "input", []) or []
        n = len(inputs)
        total_inputs += n
        # target_pop = getattr(il, "populations", None) or getattr(il, "populations", "")
        # normalize populations field to string key
        target_pop = getattr(il, "populations", None)
        if isinstance(target_pop, (list, tuple)):
            target_pop = target_pop[0] if target_pop else ""
        target_pop = str(target_pop)

        if is_inh:
            inh_inputs += n
            input_per_pop_inh[target_pop] += n
        else:
            exc_inputs += n
            input_per_pop_exc[target_pop] += n
        target_pop = getattr(il, "populations", None) or getattr(il, "populations", "")

    # pulse generators in document
    pg_list = getattr(nml_doc, "pulse_generators", []) or []
    exc_pgs = sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("exc"))
    inh_pgs = sum(1 for pg in pg_list if getattr(pg, "id", "").startswith("inh"))

    # build population-level rows (including detailed cont/elec breakdowns)
    rows = []
    for pid, r in pops_df.iterrows():
        size = max(1, int(r["size"]))
        cont = cont_stats[pid]
        elec = elec_stats[pid]
        exc_inputs_pop = input_per_pop_exc.get(pid, 0)
        inh_inputs_pop = input_per_pop_inh.get(pid, 0)
        total_out = cont["out"] + elec["out"]
        total_in = cont["in"] + elec["in"]

        # cont_out = cont_stats[pid]["out"]
        # cont_in = cont_stats[pid]["in"]
        # cont_exc_out = cont_stats[pid]["exc_out"]
        # cont_inh_out = cont_stats[pid]["inh_out"]
        # cont_exc_in = cont_stats[pid]["exc_in"]
        # cont_inh_in = cont_stats[pid]["inh_in"]

        # elec_out = elec_stats[pid]["out"]
        # elec_in = elec_stats[pid]["in"]
        # elec_exc_out = elec_stats[pid]["exc_out"]
        # elec_inh_out = elec_stats[pid]["inh_out"]
        # elec_exc_in = elec_stats[pid]["exc_in"]
        # elec_inh_in = elec_stats[pid]["inh_in"]

        # total_out = cont_out + elec_out
        # total_in = cont_in + elec_in
        # exc_inputs_pop = input_per_pop_exc.get(pid, 0)
        # inh_inputs_pop = input_per_pop_inh.get(pid, 0)
        # inputs = exc_inputs_pop + inh_inputs_pop
        # size = max(1, int(r["size"]))

        # rows.append({
        #     "pop_id": pid,
        #     "component": r["component"],
        #     "region": r["region"],
        #     "type": r["type"],
        #     "size": size,
        #     # synaptic breakdown
        #     "cont_out": cont_out,
        #     "cont_in": cont_in,
        #     "cont_exc_out": cont_exc_out,
        #     "cont_inh_out": cont_inh_out,
        #     "cont_exc_in": cont_exc_in,
        #     "cont_inh_in": cont_inh_in,
        #     # electrical breakdown
        #     "elec_out": elec_out,
        #     "elec_in": elec_in,
        #     "elec_exc_out": elec_exc_out,
        #     "elec_inh_out": elec_inh_out,
        #     "elec_exc_in": elec_exc_in,
        #     "elec_inh_in": elec_inh_in,
        #     # totals / inputs
        #     "total_out": total_out,
        #     "total_in": total_in,
        #     "inputs": inputs,
        #     "exc_inputs": exc_inputs_pop,
        #     "inh_inputs": inh_inputs_pop,
        #     # densities (per neuron)
        #     "cont_out_density": cont_out/size,
        #     "cont_in_density": cont_in/size,
        #     "elec_out_density": elec_out/size,
        #     "elec_in_density": elec_in/size,
        #     "input_density": inputs/size,
        #     "exc_input_density": (exc_inputs_pop/size),
        #     "inh_input_density": (inh_inputs_pop/size)
        # })
        rows.append({
            "pop_id": pid,
            "component": r["component"],
            "region": net.id,
            "type": r["type"],
            "size": size,
            "cont_out": cont["out"],
            "cont_in": cont["in"],
            "cont_exc_out": cont["exc_out"],
            "cont_inh_out": cont["inh_out"],
            "cont_exc_in": cont["exc_in"],
            "cont_inh_in": cont["inh_in"],
            "elec_out": elec["out"],
            "elec_in": elec["in"],
            "elec_exc_out": elec["exc_out"],
            "elec_inh_out": elec["inh_out"],
            "elec_exc_in": elec["exc_in"],
            "elec_inh_in": elec["inh_in"],
            "total_out": total_out,
            "total_in": total_in,
            "inputs": exc_inputs_pop + inh_inputs_pop,
            "exc_inputs": exc_inputs_pop,
            "inh_inputs": inh_inputs_pop,
            "cont_out_density": cont["out"]/size,
            "cont_in_density": cont["in"]/size,
            "elec_out_density": elec["out"]/size,
            "elec_in_density": elec["in"]/size,
            "input_density": (exc_inputs_pop + inh_inputs_pop)/size,
            "exc_input_density": exc_inputs_pop/size,
            "inh_input_density": inh_inputs_pop/size
        })

    pop_stats_df = pd.DataFrame(rows).set_index("pop_id")

    # aggregate summaries and percentages
    total_syn_contacts = EE + EI + IE + II
    total_elec = elec_EE + elec_II
    cont_syn_exc_total = EE + EI     # presynaptic excitatory synaptic contacts
    cont_syn_inh_total = IE + II     # presynaptic inhibitory synaptic contacts
    # elec_exc_total = elec_EE
    # elec_inh_total = elec_II

    # overall_exc_connections = cont_syn_exc_total + elec_exc_total
    # overall_inh_connections = cont_syn_inh_total + elec_inh_total
    # percentages for synaptic categories if totals non-zero
    def pct(x, tot):
        return (100.0 * x / tot) if tot else 0.0

    summary = {
        "population_counts": {
            "total_populations": len(pops_df),
            "exc_populations": int((pops_df.type=="exc").sum()),
            "inh_populations": int((pops_df.type=="inh").sum()),
            "unknown_populations": int((pops_df.type=="unknown").sum())
        },
        "cell_counts": {
            "total_cells": int(pops_df['size'].sum()) if "size" in pops_df.columns else 0,
            "exc_cells": int(pops_df[pops_df.type=="exc"]["size"].sum()) if "size" in pops_df.columns and (pops_df.type=="exc").any() else 0,
            "inh_cells": int(pops_df[pops_df.type=="inh"]["size"].sum()) if "size" in pops_df.columns and (pops_df.type=="inh").any() else 0
        },
        "synaptic_contacts": {
            "EE": int(EE), "EI": int(EI), "IE": int(IE), "II": int(II),
            "total_syn_contacts": int(total_syn_contacts),
            "pct_EE": pct(EE, total_syn_contacts),
            "pct_EI": pct(EI, total_syn_contacts),
            "pct_IE": pct(IE, total_syn_contacts),
            "pct_II": pct(II, total_syn_contacts),
            "cont_syn_exc_total": int(cont_syn_exc_total),
            "cont_syn_inh_total": int(cont_syn_inh_total),
            "pct_cont_syn_exc": pct(cont_syn_exc_total, total_syn_contacts),
            "pct_cont_syn_inh": pct(cont_syn_inh_total, total_syn_contacts)
        },
        "electrical_conductances": {
            "EE": int(elec_EE), "II": int(elec_II),
            "total_electrical": int(total_elec),
            "pct_elec_EE": pct(elec_EE, total_elec),
            "pct_elec_II": pct(elec_II, total_elec)
        },
        "overall_connections": {
            "overall_exc_connections": int(cont_syn_exc_total + elec_EE),
            "overall_inh_connections": int(cont_syn_inh_total + elec_II),
            "pct_overall_exc": pct(cont_syn_exc_total + elec_EE, cont_syn_exc_total + elec_EE + cont_syn_inh_total + elec_II),
            "pct_overall_inh": pct(cont_syn_inh_total + elec_II, cont_syn_exc_total + elec_EE + cont_syn_inh_total + elec_II)
        },
        "pulse_generators": {"exc": exc_pgs, "inh": inh_pgs},
        "inputs": {"total": total_inputs, "exc": int(exc_inputs), "inh": int(inh_inputs)},
        "per_population_table": pop_stats_df.to_dict(orient="index")
    }

    dataset = {
        "pops_df": pops_df,
        "pop_stats_df": pop_stats_df,
        "summary": summary
    }
    return dataset
