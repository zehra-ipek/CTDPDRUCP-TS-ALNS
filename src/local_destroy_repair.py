from copy import deepcopy
import math


class LocalDestroyRepair:
    """Local truck-suffix operators; existing drone sorties remain fixed."""
    def __init__(self, manager, validator, matrix, simulator=None, resume_time=None):
        self.manager, self.validator, self.matrix = manager, validator, matrix
        self.simulator, self.resume_time = simulator, resume_time
        self.destroy_weights = (1., 1., 1., 1.)
        self.repair_weights = (1., 1., 1.)
        self.operator_counts = {k: 0 for k in ('D1','D2','D3','D4','R1','R2','R3')}

    def get_pair(self, solution, pair_id):
        return next(p for p in solution.vehicle_pairs if p.pair_id == pair_id)

    def get_removable_customers(self, solution, pair_id):
        pair = self.get_pair(solution, pair_id)
        protected = set(self.manager.get_protected_customers(pair_id))
        for sortie in pair.sorties:
            protected.update((sortie.launch_node, sortie.recovery_node))
        protected.add(self.validator.committed_next_node)
        return [c for c in pair.truck_route if c and c not in protected]

    def insertion_cost(self, route, customer, index):
        d = self.matrix.truck_distance
        a,b = route[index-1],route[index]
        return d(a,customer)+d(customer,b)-d(a,b)

    def arrivals(self, route, pair_id):
        start = len(self.validator.frozen_route)-1
        truck = next(t for t in self.matrix.instance.trucks if t.truck_id == pair_id)
        clock = self.resume_time if self.resume_time is not None else (self.simulator.trucks[pair_id].current_time if self.simulator else 0.)
        result = {}
        for a,b in zip(route[start:],route[start+1:]):
            clock += self.matrix.truck_distance(a,b)/truck.speed
            if b:
                result[b] = clock
                clock += self.matrix.instance.get_customer(b).service_time
        return result

    def probability(self, customer, time):
        if self.simulator and self.simulator.config.data.get('deterministic',False):
            return 1.
        return self.matrix.instance.get_customer(customer).home_probabilities[max(0,min(7,int(time//60)))]

    def destroy(self, route, removable, q, rng, operator, pair_id):
        count = min(q,len(removable))
        if not count: return []
        if operator == 'D1': return rng.sample(removable,count)
        if operator == 'D2':
            def saving(c):
                i=route.index(c); reduced=route[:i]+route[i+1:]
                return self.insertion_cost(reduced,c,i)
            ranked=sorted(removable,key=saving,reverse=True)
        elif operator == 'D3':
            anchor=rng.choice(removable)
            ranked=sorted(removable,key=lambda c:self.matrix.truck_distance(anchor,c))
        elif operator == 'D4':
            arrivals=self.arrivals(route,pair_id)
            ranked=sorted(removable,key=lambda c:self.probability(c,arrivals[c]))
        else: raise ValueError('Unknown destroy operator')
        return ranked[:count]

    def generate_candidate(self, solution, pair_id, q, rng, destroy_operator=None, repair_operator=None):
        d=destroy_operator or rng.choices(('D1','D2','D3','D4'),weights=self.destroy_weights)[0]
        r=repair_operator or rng.choices(('R1','R2','R3'),weights=self.repair_weights)[0]
        self.operator_counts[d]+=1; self.operator_counts[r]+=1
        candidate=deepcopy(solution); pair=self.get_pair(candidate,pair_id); route=pair.truck_route
        removed=self.destroy(route,self.get_removable_customers(candidate,pair_id),q,rng,d,pair_id)
        for c in removed: route.remove(c)
        deferred=self.manager.deferred_by_pair[pair_id]-self.manager.attempted_customers-set(pair.get_truck_customers())-set(pair.get_drone_customers())-set(removed)
        removed.extend(sorted(deferred))
        if not removed: return None
        first=len(self.validator.frozen_route)+(self.validator.committed_next_node is not None)
        active=self.manager.get_active_sortie(pair_id)
        rate=float(self.simulator.config.get('cost','truck_cost_per_km')) if self.simulator else 1.
        while removed:
            options=[]
            for c in removed:
                start=max(first,route.index(active.recovery_node)+1) if c in deferred and active else first
                positions=[]
                for i in range(start,len(route)):
                    score=rate*self.insertion_cost(route,c,i)
                    if r=='R3':
                        proposed=route[:i]+[c]+route[i:]
                        score+=sum(2*rate*self.matrix.truck_distance(0,k)*(1-self.probability(k,t)) for k,t in self.arrivals(proposed,pair_id).items())
                    positions.append((score,i))
                if not positions: continue
                positions.sort(); best,i=positions[0]
                regret=positions[1][0]-best if len(positions)>1 else math.inf
                options.append((-regret if r=='R2' else best,best,c,i))
            if not options: return None
            _,_,c,i=min(options); route.insert(i,c); removed.remove(c)
        return candidate if self.validator.is_valid(candidate) else None
