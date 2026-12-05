def get_connection_statistics(summary):
    synaptic = summary.get("synaptic_contacts")
    if synaptic is None:
        synaptic = summary.get("synaptic_connections")

    electrical = summary.get("electrical_conductances")
    if electrical is None:
        electrical = summary.get("electrical_connections")

    if not isinstance(synaptic, dict):
        raise KeyError("Summary is missing synaptic_contacts/synaptic_connections")
    if not isinstance(electrical, dict):
        raise KeyError(
            "Summary is missing electrical_conductances/electrical_connections"
        )

    groups = ("EE", "EI", "IE", "II")
    missing_synaptic = [group for group in groups if group not in synaptic]
    missing_electrical = [group for group in ("EE", "II") if group not in electrical]
    if missing_synaptic:
        raise KeyError(f"Synaptic connection statistics missing: {missing_synaptic}")
    if missing_electrical:
        raise KeyError(
            f"Electrical connection statistics missing: {missing_electrical}"
        )

    return (
        {group: synaptic[group] for group in groups},
        {group: electrical.get(group, 0) for group in groups},
    )


def get_ei_ratio_and_seed(excitatory_connections, inhibitory_connections):
    if inhibitory_connections > 0:
        ratio = excitatory_connections / inhibitory_connections
        seed = int(ratio * 420) if excitatory_connections > 0 else 30
    elif excitatory_connections > 0:
        ratio = float("inf")
        seed = 30
    else:
        ratio = 0.0
        seed = 0

    return ratio, seed
