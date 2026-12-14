"""Strict, transactional vehicle-pair elimination for TS-ALNS."""
from time_budget import check_active_budget
from copy import deepcopy
import math
from efprc import EFPRC

class VehiclePairElimination:
    def __init__(self, instance, config, matrix, seed=0):
        self.instance = instance
        self.efprc = EFPRC(instance, config, matrix, seed)

    def run(self, solution):
        check_active_budget()
        objective = self.efprc.objective
        baseline = objective.evaluate(solution, allow_unserved=False)
        if not baseline['feasible'] or not baseline['complete'] or not math.isfinite(baseline['z_total']):
            raise ValueError('VPE requires a complete feasible solution')
        active = [p for p in solution.vehicle_pairs if p.get_truck_customers() or p.get_drone_customers()]
        result = dict(accepted=False, solution=deepcopy(solution), objective=baseline, evaluations=1, reason='single_active_pair', eliminated_pair=None)
        if len(active) < 2:
            return result
        donor = min(active, key=lambda p: (len(p.get_truck_customers())+len(p.get_drone_customers()), p.pair_id))
        targets = {p.pair_id for p in active if p.pair_id != donor.pair_id}
        ids = donor.get_truck_customers()+donor.get_drone_customers()
        current = deepcopy(solution)
        p = self.efprc.get_pair(current, donor.pair_id)
        p.truck_route = [self.instance.depot.depot_id]*2
        p.sorties = []
        current.unserved_customers = sorted(ids)
        for cid in sorted(ids, key=lambda c: (-self.instance.get_customer(c).weight,c)):
            check_active_budget()
            best = None
            for option in self.efprc.generate_candidates(current,cid):
                check_active_budget()
                if option['pair_id'] not in targets:
                    continue
                ev = objective.evaluate(option['solution'], allow_unserved=True)
                result['evaluations'] += 1
                if ev['feasible'] and math.isfinite(ev['z_total']) and (best is None or ev['z_total'] < best[0]-1e-9):
                    best = (ev['z_total'],option['solution'])
            if best is None:
                result['reason'] = 'no_feasible_insertion'
                return result
            current = best[1]
        ev = objective.evaluate(current, allow_unserved=False)
        result['evaluations'] += 1
        if ev['feasible'] and ev['complete'] and ev['z_total'] < baseline['z_total']-1e-9:
            result.update(accepted=True,solution=current,objective=ev,reason='improved',eliminated_pair=donor.pair_id)
        else:
            result['reason'] = 'no_strict_improvement'
        return result
