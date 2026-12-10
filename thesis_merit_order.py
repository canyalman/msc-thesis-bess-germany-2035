"""Germany-wide merit-order reconstruction for one snapshot (supply stack of the solved model).

Ported unchanged in method from
``bess_fixed_nonde_co2_price_2026-09-23/bess_fixed_nonde_co2_price_3h_2035_merit_order_15_35_55.ipynb``:

- Generators: block width is available output ``p_nom_opt x p_max_pu``, height the marginal cost.
- Thermal and other links feeding German electricity buses: width is electrical output capacity,
  height the input-bus value plus link cost, net of co-product (heat) value, divided by the
  electrical efficiency. The CO2-atmosphere value enters through the input bus.
- Storage: block at the realised nodal opportunity value (battery discharge through its link).
- Imports and transfers: only the realised incoming flow, valued at the source node.

The stack is an illustration of the solved dispatch, not a literal single-node clearing curve:
Germany has eight AC nodes with different prices.
"""
import numpy as np
import pandas as pd

ELECTRIC_CARRIERS = {"AC", "low voltage"}
TRANSFER_CARRIERS = {"DC", "electricity distribution grid"}
FOLDED_GROUPS = {
    "Oil": "Other supply and transfers",
    "Hydrogen power": "Other supply and transfers",
    "Domestic transfers": "Other supply and transfers",
    "Distribution-level return": "Other supply and transfers",
    "Other supply": "Other supply and transfers",
}


def nominal(frame, attr):
    opt = f"{attr}_opt"
    if opt in frame.columns:
        return frame[opt].fillna(frame[attr]).astype(float)
    return frame[attr].astype(float)


def at_snapshot(dynamic, static, snapshot, names):
    values = pd.Series(static, index=names, dtype=float).copy()
    if dynamic is not None and not dynamic.empty:
        columns = dynamic.columns.intersection(names)
        if len(columns):
            values.loc[columns] = dynamic.loc[snapshot, columns].astype(float)
    return values


def bus_country(n, bus):
    if bus in n.buses.index and str(n.buses.at[bus, "country"]):
        return str(n.buses.at[bus, "country"])
    return str(bus)[:2]


def de_electric_buses(n):
    de = n.buses.country.eq("DE") | n.buses.index.to_series().str.startswith("DE")
    return n.buses.index[de & n.buses.carrier.isin(ELECTRIC_CARRIERS)]


def de_ac_buses(n):
    buses = de_electric_buses(n)
    return buses[n.buses.loc[buses, "carrier"].eq("AC")]


def ac_zone(bus, ac_buses):
    matches = [candidate for candidate in ac_buses if str(bus).startswith(candidate)]
    return max(matches, key=len) if matches else None


def classify_carrier(carrier):
    value = str(carrier).lower()
    if value == "battery discharger":
        return "Utility BESS"
    if value == "home battery discharger":
        return "Home battery"
    if "solar" in value:
        return "Solar PV"
    if "onwind" in value:
        return "Onshore wind"
    if "offwind" in value:
        return "Offshore wind"
    if any(term in value for term in ["ror", "hydro", "phs"]):
        return "Hydro and PHS"
    if any(term in value for term in ["biomass", "biogas", "waste"]):
        return "Biomass and waste"
    if any(term in value for term in ["coal", "lignite"]):
        return "Coal and lignite"
    if "gas chp" in value:
        return "Gas CHP"
    if "ccgt" in value and "h2" not in value:
        return "CCGT"
    if "ocgt" in value and "h2" not in value:
        return "OCGT"
    if "oil" in value:
        return "Oil"
    if any(term in value for term in ["h2 ccgt", "h2 ocgt", "h2 fuel cell", "h2 chp"]):
        return "Hydrogen power"
    return "Other supply"


def component_port_flow(n, component, port, snapshot, names):
    dynamic = getattr(n, f"{component}_t")
    table = getattr(dynamic, f"p{port}", pd.DataFrame())
    return table.reindex(index=[snapshot], columns=names).fillna(0.0).iloc[0]


def region_balance(n, snapshot, region_buses):
    region = set(region_buses)
    contributions = []
    generators = n.generators.index[n.generators.bus.isin(region)]
    if len(generators):
        contributions.extend(n.generators_t.p.loc[snapshot, generators].astype(float).tolist())
    loads = n.loads.index[n.loads.bus.isin(region)]
    if len(loads):
        load_table = getattr(n.loads_t, "p", pd.DataFrame())
        if load_table.empty:
            load_table = n.loads_t.p_set
        contributions.extend((-load_table.loc[snapshot, loads].astype(float)).tolist())
    stores = n.stores.index[n.stores.bus.isin(region)]
    if len(stores):
        contributions.extend(n.stores_t.p.loc[snapshot, stores].astype(float).tolist())
    storage_units = n.storage_units.index[n.storage_units.bus.isin(region)]
    if len(storage_units):
        contributions.extend(n.storage_units_t.p.loc[snapshot, storage_units].astype(float).tolist())
    for component in ["links", "lines", "transformers"]:
        frame = getattr(n, component)
        if frame.empty:
            continue
        net = pd.Series(0.0, index=frame.index)
        max_port = 4 if component == "links" else 1
        for port in range(max_port + 1):
            bus_col = f"bus{port}"
            if bus_col not in frame.columns:
                continue
            names = frame.index[frame[bus_col].isin(region)]
            if len(names):
                net.loc[names] -= component_port_flow(n, component, port, snapshot, names)
        contributions.extend(net[net.ne(0.0)].tolist())
    values = np.asarray(contributions, dtype=float)
    supply = values[values > 0].sum() / 1e3
    withdrawal = -values[values < 0].sum() / 1e3
    return {"actual_supply_gw": supply, "total_withdrawal_gw": withdrawal,
            "balance_residual_mw": (supply - withdrawal) * 1e3}


def final_electric_load(n):
    buses = de_electric_buses(n)
    names = n.loads.index[n.loads.bus.isin(buses)]
    table = getattr(n.loads_t, "p", pd.DataFrame())
    if table.empty:
        table = n.loads_t.p_set
    return table.reindex(index=n.snapshots, columns=names).fillna(0.0)


def germany_load_weighted_price(n, snapshot):
    load = final_electric_load(n).loc[snapshot]
    ac_buses = de_ac_buses(n)
    zones = n.loads.loc[load.index, "bus"].map(lambda bus: ac_zone(bus, ac_buses))
    prices = zones.map(n.buses_t.marginal_price.loc[snapshot])
    valid = prices.notna() & load.gt(0.0)
    return float(np.average(prices.loc[valid], weights=load.loc[valid]))


def effective_link_cost(n, name, snapshot, electric_output_ports):
    link = n.links.loc[name]
    input_price = float(n.buses_t.marginal_price.at[snapshot, link.bus0])
    link_cost = float(link.marginal_cost)
    electric_efficiency, coproduct_value = 0.0, 0.0
    for port in range(1, 5):
        bus_col = f"bus{port}"
        eff_col = "efficiency" if port == 1 else f"efficiency{port}"
        if bus_col not in link.index:
            continue
        bus = link.get(bus_col, "")
        efficiency = float(link.get(eff_col, 0.0))
        if not bus:
            continue
        if port in electric_output_ports:
            electric_efficiency += efficiency
        elif bus in n.buses.index:
            coproduct_value += efficiency * float(n.buses_t.marginal_price.at[snapshot, bus])
    if electric_efficiency <= 0:
        return np.nan
    return (input_price + link_cost - coproduct_value) / electric_efficiency


def add_generator_blocks(n, snapshot, region, rows):
    names = n.generators.index[n.generators.bus.isin(region)]
    if not len(names):
        return
    pmax = at_snapshot(n.generators_t.p_max_pu, n.generators.loc[names, "p_max_pu"], snapshot, names).clip(lower=0.0)
    marginal = at_snapshot(n.generators_t.marginal_cost, n.generators.loc[names, "marginal_cost"], snapshot, names)
    available = nominal(n.generators.loc[names], "p_nom") * pmax
    dispatch = n.generators_t.p.loc[snapshot, names].clip(lower=0.0)
    for name in names:
        avail_gw = max(float(available[name]), float(dispatch[name]), 0.0) / 1e3
        if avail_gw < 1e-5:
            continue
        rows.append({"asset": name, "component": "Generator", "carrier": n.generators.at[name, "carrier"],
                     "group": classify_carrier(n.generators.at[name, "carrier"]), "available_gw": avail_gw,
                     "dispatch_gw": max(float(dispatch[name]), 0.0) / 1e3,
                     "effective_cost_eur_mwh": float(marginal[name]), "cost_basis": "Generator marginal_cost"})


def add_generation_link_blocks(n, snapshot, region, rows):
    pmax_all = at_snapshot(n.links_t.p_max_pu, n.links.p_max_pu, snapshot, n.links.index).clip(lower=0.0)
    for name, link in n.links.iterrows():
        if link.carrier in TRANSFER_CARRIERS or link.bus0 in region:
            continue
        output_ports, output_efficiency, dispatch_mw = [], 0.0, 0.0
        for port in range(1, 5):
            bus_col = f"bus{port}"
            eff_col = "efficiency" if port == 1 else f"efficiency{port}"
            if bus_col not in link.index:
                continue
            bus = link.get(bus_col, "")
            efficiency = float(link.get(eff_col, 0.0))
            if bus in region and efficiency > 0:
                output_ports.append(port)
                output_efficiency += efficiency
                dispatch_mw += max(-float(component_port_flow(n, "links", port, snapshot, [name]).iloc[0]), 0.0)
        if not output_ports:
            continue
        nominal_input = float(link.p_nom_opt if pd.notna(link.p_nom_opt) else link.p_nom)
        available_mw = max(nominal_input * float(pmax_all[name]) * output_efficiency, dispatch_mw, 0.0)
        if available_mw < 0.01:
            continue
        rows.append({"asset": name, "component": "Link", "carrier": link.carrier,
                     "group": classify_carrier(link.carrier), "available_gw": available_mw / 1e3,
                     "dispatch_gw": dispatch_mw / 1e3,
                     "effective_cost_eur_mwh": effective_link_cost(n, name, snapshot, output_ports),
                     "cost_basis": "Input-bus value plus Link cost, net of co-products"})


def transfer_group(n, source_buses, carrier):
    if any(bus_country(n, bus) != "DE" for bus in source_buses):
        return "Cross-border imports"
    if carrier == "electricity distribution grid":
        return "Distribution-level return"
    return "Domestic transfers"


def add_link_transfer_blocks(n, snapshot, region, rows):
    for name in n.links.index[n.links.carrier.isin(TRANSFER_CARRIERS)]:
        link = n.links.loc[name]
        region_flow, source_value, source_buses = 0.0, 0.0, []
        for port in range(2):
            bus = link[f"bus{port}"]
            flow = float(component_port_flow(n, "links", port, snapshot, [name]).iloc[0])
            if bus in region:
                region_flow += flow
            elif flow > 1e-6:
                source_buses.append(bus)
                source_value += flow * float(n.buses_t.marginal_price.at[snapshot, bus])
        delivered_mw = -region_flow
        if delivered_mw <= 0.01:
            continue
        p0 = float(component_port_flow(n, "links", 0, snapshot, [name]).iloc[0])
        source_value += max(p0, 0.0) * float(link.marginal_cost)
        destination_prices = [float(n.buses_t.marginal_price.at[snapshot, link[f"bus{port}"]])
                              for port in range(2) if link[f"bus{port}"] in region]
        cost = source_value / delivered_mw if source_value else float(np.mean(destination_prices))
        rows.append({"asset": name, "component": "Link transfer", "carrier": link.carrier,
                     "group": transfer_group(n, source_buses, link.carrier), "available_gw": delivered_mw / 1e3,
                     "dispatch_gw": delivered_mw / 1e3, "effective_cost_eur_mwh": cost,
                     "cost_basis": "Realized delivered flow valued at source node"})


def add_line_transfer_blocks(n, snapshot, region, rows):
    for name, line in n.lines.iterrows():
        flows = {0: float(component_port_flow(n, "lines", 0, snapshot, [name]).iloc[0]),
                 1: float(component_port_flow(n, "lines", 1, snapshot, [name]).iloc[0])}
        region_flow = sum(flows[p] for p in [0, 1] if line[f"bus{p}"] in region)
        delivered_mw = -region_flow
        if delivered_mw <= 0.01:
            continue
        source_value, source_buses = 0.0, []
        for port in [0, 1]:
            bus = line[f"bus{port}"]
            if bus not in region and flows[port] > 1e-6:
                source_buses.append(bus)
                source_value += flows[port] * float(n.buses_t.marginal_price.at[snapshot, bus])
        destination_prices = [float(n.buses_t.marginal_price.at[snapshot, line[f"bus{port}"]])
                              for port in [0, 1] if line[f"bus{port}"] in region]
        cost = source_value / delivered_mw if source_value else float(np.mean(destination_prices))
        rows.append({"asset": name, "component": "Line transfer", "carrier": line.carrier,
                     "group": transfer_group(n, source_buses, "Line"), "available_gw": delivered_mw / 1e3,
                     "dispatch_gw": delivered_mw / 1e3, "effective_cost_eur_mwh": cost,
                     "cost_basis": "Realized delivered flow valued at source node"})


def add_direct_storage_blocks(n, snapshot, region, rows):
    units = n.storage_units.index[n.storage_units.bus.isin(region)]
    if len(units):
        pmax = at_snapshot(n.storage_units_t.p_max_pu, n.storage_units.loc[units, "p_max_pu"], snapshot,
                           units).clip(lower=0.0)
        available = nominal(n.storage_units.loc[units], "p_nom") * pmax
        dispatch = n.storage_units_t.p_dispatch.loc[snapshot, units].clip(lower=0.0)
        for name in units:
            avail_mw = max(float(available[name]), float(dispatch[name]), 0.0)
            if avail_mw < 0.01:
                continue
            bus = n.storage_units.at[name, "bus"]
            rows.append({"asset": name, "component": "StorageUnit", "carrier": n.storage_units.at[name, "carrier"],
                         "group": "Hydro and PHS", "available_gw": avail_mw / 1e3,
                         "dispatch_gw": float(dispatch[name]) / 1e3,
                         "effective_cost_eur_mwh": float(n.buses_t.marginal_price.at[snapshot, bus]),
                         "cost_basis": "Realized nodal opportunity value"})
    stores = n.stores.index[n.stores.bus.isin(region)]
    if len(stores):
        dispatch = n.stores_t.p.loc[snapshot, stores].clip(lower=0.0)
        for name in stores[dispatch.gt(0.01)]:
            bus = n.stores.at[name, "bus"]
            rows.append({"asset": name, "component": "Store", "carrier": n.stores.at[name, "carrier"],
                         "group": classify_carrier(n.stores.at[name, "carrier"]),
                         "available_gw": float(dispatch[name]) / 1e3, "dispatch_gw": float(dispatch[name]) / 1e3,
                         "effective_cost_eur_mwh": float(n.buses_t.marginal_price.at[snapshot, bus]),
                         "cost_basis": "Realized nodal opportunity value"})


def merit_order(n, snapshot):
    """Grouped Germany-wide supply blocks and the solved balance/price at one snapshot."""
    snapshot = pd.Timestamp(snapshot)
    region = set(de_electric_buses(n))
    rows = []
    add_generator_blocks(n, snapshot, region, rows)
    add_generation_link_blocks(n, snapshot, region, rows)
    add_direct_storage_blocks(n, snapshot, region, rows)
    add_link_transfer_blocks(n, snapshot, region, rows)
    add_line_transfer_blocks(n, snapshot, region, rows)
    blocks = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=["effective_cost_eur_mwh"])
    balance = region_balance(n, snapshot, region)
    residual_supply = balance["actual_supply_gw"] - blocks.dispatch_gw.sum()
    if residual_supply > 1e-4:
        blocks = pd.concat([blocks, pd.DataFrame([{
            "asset": "Unclassified balance supply", "component": "Balance residual", "carrier": "other",
            "group": "Other supply", "available_gw": residual_supply, "dispatch_gw": residual_supply,
            "effective_cost_eur_mwh": germany_load_weighted_price(n, snapshot),
            "cost_basis": "Residual positive injection"}])], ignore_index=True)
    blocks["cost_round"] = blocks.effective_cost_eur_mwh.round(1)
    grouped = blocks.groupby(["group", "cost_round"], as_index=False).agg(
        available_gw=("available_gw", "sum"), dispatch_gw=("dispatch_gw", "sum"))
    grouped = grouped.rename(columns={"cost_round": "effective_cost_eur_mwh"})
    grouped["available_gw"] = grouped[["available_gw", "dispatch_gw"]].max(axis=1)
    grouped["group"] = grouped.group.replace(FOLDED_GROUPS)
    grouped = grouped.sort_values(["effective_cost_eur_mwh", "group"]).reset_index(drop=True)
    de_prices = n.buses_t.marginal_price.loc[snapshot, de_ac_buses(n)]
    summary = {
        "snapshot": snapshot, "price_eur_mwh": germany_load_weighted_price(n, snapshot),
        "de_price_min_eur_mwh": float(de_prices.min()), "de_price_max_eur_mwh": float(de_prices.max()),
        **balance, "unclassified_supply_gw": max(float(residual_supply), 0.0),
        "utility_bess_discharge_gw": float(grouped.loc[grouped.group.eq("Utility BESS"), "dispatch_gw"].sum()),
    }
    return grouped, summary
