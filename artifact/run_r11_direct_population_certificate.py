#!/usr/bin/env python3
"""Direct exact deployment-prior certificate for the Berlin workload.

When the deployment prior has explicit finite support, solving the node
relaxation for that prior directly is always at least as informative as
transferring a certificate from a coreset prior.  This script archives the
repaired exact LP dual that was previously used only as an unverified sanity
number.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from r13_berlin_source import load_berlin_source
from r13_exact_chain import npz_metadata_arrays, sha256_file, source_metadata

from run_berlin_prior_transfer import (
    EPSILON, NET_FILE, TRIPS_FILE, load_zone_coordinates, node_lower,
    od_conditioned_loss, parse_network, parse_trips_fraction, zone_shortest_paths,
)

HERE=Path(__file__).resolve().parent
CERT=HERE/'certificates'/'r11_population'/'berlin_full_prior_node_lower_eps0.8_v1.npz'
OUT=HERE/'results'/'r11_direct_population_certificate.csv'
CERT.parent.mkdir(parents=True,exist_ok=True); OUT.parent.mkdir(exist_ok=True)
SOURCE=HERE/'certificates'/'berlin_matched'/'berlin_prior_transfer_coreset13_eps0.8_v1.npz'
R10=HERE/'certificates'/'berlin_matched'/'berlin_global_transfer_modulus_eps0.8_v1.npz'


def main():
    source=load_berlin_source()
    coords=load_zone_coordinates(HERE/'data'/'berlin-tiergarten_zone_nodes.csv')
    adjacency,_=parse_network(NET_FILE); shortest=zone_shortest_paths(adjacency)
    demand_float=np.asarray([[float(v) for v in row] for row in parse_trips_fraction(TRIPS_FILE)])
    loss=od_conditioned_loss(shortest,demand_float)
    demand_exact=parse_trips_fraction(TRIPS_FILE)
    origin=[sum(row,Fraction(0)) for row in demand_exact]; total=sum(origin,Fraction(0)); mu=[x/total for x in origin]
    lf=[[Fraction.from_float(float(x)) for x in row] for row in loss]
    site_mu=[[mu[i]*lf[i][k] for k in range(len(coords))] for i in range(len(coords))]
    lower,min_reduced,seconds,cuts,alpha,dual_mu,dual_nu,c_exact=node_lower(coords,site_mu,EPSILON)
    with np.load(SOURCE,allow_pickle=False) as d:
        deployed=Fraction(int(d['population_objective_numerator'].item()),int(d['population_objective_denominator'].item()))
        old_transfer_bound=Fraction(int(d['bound_numerator'].item()),int(d['bound_denominator'].item()))
        deployed_mechanism=str(d['mechanism_file'].item())
        deployed_mechanism_sha256=str(d['mechanism_sha256'].item())
    with np.load(R10,allow_pickle=False) as d:
        transfer_bound=Fraction(int(d['new_bound_numerator'].item()),int(d['new_bound_denominator'].item()))
    excess=deployed-lower
    metadata=npz_metadata_arrays(source_metadata(zone_file=source.zone_file,network_file=source.network_file,trips_file=source.trips_file,coords=source.coords,prior=source.prior_exact,prior_float=source.prior_float,task_loss=source.task_loss))
    np.savez_compressed(CERT,
        schema_version=np.array('cfem-r11-direct-population-node-lower-v2'),coords=coords,
        epsilon_numerator=np.array(str(EPSILON.numerator)),epsilon_denominator=np.array(str(EPSILON.denominator)),
        prior_numerator=np.asarray([str(x.numerator) for x in mu]),prior_denominator=np.asarray([str(x.denominator) for x in mu]),
        task_loss=loss,cuts=np.asarray(cuts,dtype=np.int32),alpha=alpha,
        c_numerator=np.asarray([str(x.numerator) for x in c_exact]),c_denominator=np.asarray([str(x.denominator) for x in c_exact]),
        dual_mu=np.asarray(dual_mu,dtype=np.float64),
        dual_nu_numerator=np.asarray([str(x.numerator) for x in dual_nu]),dual_nu_denominator=np.asarray([str(x.denominator) for x in dual_nu]),
        lower_numerator=np.array(str(lower.numerator)),lower_denominator=np.array(str(lower.denominator)),
        min_reduced_numerator=np.array(str(min_reduced.numerator)),min_reduced_denominator=np.array(str(min_reduced.denominator)),
        deployed_numerator=np.array(str(deployed.numerator)),deployed_denominator=np.array(str(deployed.denominator)),
        excess_numerator=np.array(str(excess.numerator)),excess_denominator=np.array(str(excess.denominator)),
        source_transfer_bound_numerator=np.array(str(transfer_bound.numerator)),source_transfer_bound_denominator=np.array(str(transfer_bound.denominator)),
        old_transfer_bound_numerator=np.array(str(old_transfer_bound.numerator)),old_transfer_bound_denominator=np.array(str(old_transfer_bound.denominator)),
        source_certificate=np.array(str(SOURCE.relative_to(HERE))),
        source_certificate_sha256=np.array(sha256_file(SOURCE)),
        source_global_certificate=np.array(str(R10.relative_to(HERE))),
        source_global_certificate_sha256=np.array(sha256_file(R10)),
        deployed_mechanism=np.array(deployed_mechanism),
        deployed_mechanism_sha256=np.array(deployed_mechanism_sha256),
        **metadata)
    row={
        'epsilon':float(EPSILON),'nodes':len(coords),'reports':len(coords),
        'exact_deployment_prior_node_lower':float(lower),'exact_deployed_objective':float(deployed),
        'direct_certified_excess':float(excess),'r10_transfer_certified_excess':float(transfer_bound),'r9_wasserstein_certified_excess':float(old_transfer_bound),
        'reduction_vs_r10_transfer_pct':100*(1-float(excess/transfer_bound)),
        'reduction_vs_r9_wasserstein_pct':100*(1-float(excess/old_transfer_bound)),
        'minimum_exact_reduced_cost':float(min_reduced),'solve_seconds':seconds,
        'certificate_file':str(CERT.relative_to(HERE)),
        'statement':'direct node relaxation lower <= unrestricted continuous optimum under the explicit deployment prior',
    }
    pd.DataFrame([row]).to_csv(OUT,index=False); print(json.dumps(row,indent=2,sort_keys=True))

if __name__=='__main__': main()
