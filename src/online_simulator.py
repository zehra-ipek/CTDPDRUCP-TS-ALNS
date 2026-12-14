"""Event-driven execution baseline; no reactive route optimizer yet."""
import heapq
from copy import deepcopy
from online_execution import OnlineExecution
from execution_state import TruckExecutionState, DroneExecutionState
from residual_route import ResidualRouteManager
from dynamic_sortie import DynamicSortieEvaluator
from structural import StructuralValidator
from eligibility import EligibilityValidator

EPS = 1e-9

class OnlineSimulator:
    def __init__(self, instance, config, matrix, seed=0):
        self.instance, self.config, self.matrix = instance, config, matrix
        self.seed = seed
        self.reactive = False

    def schedule(self, time, kind, p, data=None):
        heapq.heappush(
            self.events,
            (time, self.sequence, kind, p, data)
        )
        self.sequence += 1
    def initialize(self, solution):
        if not StructuralValidator(self.instance).validate_solution(solution, self.config.get("constraints", "max_customers_per_sortie"))["feasible"]:
            raise ValueError("Invalid initial route structure")
        if not EligibilityValidator(self.instance).check_solution_eligibility(solution)["feasible"]:
            raise ValueError("Invalid drone eligibility")
        self.routes = ResidualRouteManager(solution)
        self.solution = self.routes.solution
        self.execution = OnlineExecution(self.instance, self.config, self.seed)
        self.evaluator = DynamicSortieEvaluator(self.instance, self.matrix)
        self.events, self.sequence = [], 0
        self.trucks, self.drones, self.status = {}, {}, {}
        self.event_history, self.truncations = [], []
        self.replans = []
        self.replan_requested = set()
        self.tm = {t.truck_id:t for t in self.instance.trucks}
        self.dm = {d.drone_id:d for d in self.instance.drones}
        self.empty = float(self.config.get('vehicle','drone_empty_weight'))
        self.horizon = float(self.config.get('time','depot_latest'))
        for pair in self.solution.vehicle_pairs:
            p = pair.pair_id
            t, d = self.tm[p], self.dm[p]
            ids = pair.get_truck_customers()+pair.get_drone_customers()
            load = self.empty + sum(self.instance.get_customer(c).weight for c in ids if self.instance.get_customer(c).is_delivery())
            self.trucks[p] = TruckExecutionState(p,t.capacity,current_load=load)
            self.drones[p] = DroneExecutionState(p,d.capacity,battery_capacity=d.energy_wh,remaining_battery=d.energy_wh,empty_weight=self.empty,energy_factor=float(self.config.get('energy','eta_wh_per_kg_min')))
            self.status[p] = dict(service_done=True, moving=False, recovery=False, flight=False, truck_eta=0., truck_target=0, service_end=0., truck_event=None)

    def service(self, p, node, time, vehicle):
        c = self.instance.get_customer(node)
        if not c.time_window[0]-EPS <= time <= c.time_window[1]+EPS:
            raise ValueError(f'Time window violation at {node}')
        # Preview on a copy so a physically impossible service is not committed.
        trial = deepcopy(self.execution)
        e = trial.execute_service(node,time,vehicle.current_load,vehicle.capacity,self.forced.get(node))
        if not e.capacity_feasible:
            raise ValueError(f'Capacity violation at {node}')
        if isinstance(vehicle,DroneExecutionState) and vehicle.calculate_energy(e.service_duration)>vehicle.remaining_battery+EPS:
            raise ValueError(f'Insufficient service energy at {node}')
        self.execution = trial
        self.routes.record_attempt(node,e.present)
        if not e.present:
            self.replan_requested.add(p)
        self.event_history.append(dict(pair_id=p,customer_id=node,arrival_time=time,present=e.present,load_after=max(0.,e.load_after),requires_replanning=e.requires_replanning,mode='drone' if isinstance(vehicle,DroneExecutionState) else 'truck'))
        return e

    def truck_next(self,p,time):
        t,s = self.trucks[p],self.status[p]
        if s['moving'] or not s['service_done'] or s['recovery']:
            return
        active = self.routes.get_active_sortie(p)
        if active and t.current_node == active.recovery_node:
            self.try_recover(p,time)
            return
        if self.reactive and p in self.replan_requested and t.drone_onboard and not self.drones[p].airborne and active is None:
            self.replan_requested.discard(p)
            self.replan(p,time)
        for sortie in self.routes.get_pair(p).sorties:
            if sortie.launch_node == t.current_node and (p,sortie.sortie_index) not in self.routes.completed_sorties and active is None:
                s['moving']=True
                self.schedule(time+self.dm[p].launch_time,'launch',p,sortie.sortie_index)
                return
        route=self.routes.get_residual_truck_route(p)
        if len(route)<=1:
            t.current_time=time
            return
        node=route[1]
        t.current_time=time
        eta=time+self.matrix.truck_distance(t.current_node,node)/self.tm[p].speed
        s.update(moving=True,truck_eta=eta,truck_target=node)
        self.schedule(eta,'truck_arrival',p,node)

    def replan(self,p,time):
        from fast_alns import FastALNS
        from residual_validation import ResidualRouteValidator
        from residual_feasibility import ResidualFeasibilityEvaluator
        from local_destroy_repair import LocalDestroyRepair
        validator=ResidualRouteValidator(self.routes,p)
        evaluator=ResidualFeasibilityEvaluator(self,validator,p,resume_time=time)
        operators=LocalDestroyRepair(self.routes,validator,self.matrix,self,time)
        result=FastALNS(self.config,self.seed+len(self.replans)).optimize(
            self.routes.solution,p,operators.generate_candidate,evaluator.evaluate,validator.is_valid)
        applied=result['success'] and result['improved']
        if applied:
            self.routes.solution=deepcopy(result['solution'])
            self.solution=self.routes.solution
            pair=self.routes.get_pair(p)
            self.routes.deferred_by_pair[p].difference_update(pair.get_truck_customers()+pair.get_drone_customers())
        self.replans.append({k:v for k,v in result.items() if k!='solution'} | {'time':time,'applied':applied,'operator_counts':operators.operator_counts.copy()})

    def forecast_recovery(self,p,time):
        t,s=self.trucks[p],self.status[p]
        target=self.drones[p].recovery_node
        route=self.routes.get_residual_truck_route(p)
        if t.current_node==target:
            return time,t.current_load+(s['truck_event'].load_change if s['truck_event'] else 0.)
        clock=max(time,s['service_end'])
        load=t.current_load+(s['truck_event'].load_change if s['truck_event'] else 0.)
        prev=route[0]
        for node in route[1:]:
            clock=s['truck_eta'] if s['moving'] and prev==route[0] else clock+self.matrix.truck_distance(prev,node)/self.tm[p].speed
            c=self.instance.get_customer(node)
            if node==target:
                # Conservative reserve for a pickup at the recovery node.
                return clock,load+ (c.weight if c.is_pickup() else 0.)
            clock+=c.service_time
            load+=c.weight if c.is_pickup() else -c.weight
            prev=node
        raise ValueError('Recovery node missing')

    def drone_next(self,p,time):
        d,s=self.drones[p],self.status[p]
        route=self.routes.get_residual_drone_route(p)
        remaining=route[1:-1]
        ready,truck_load=self.forecast_recovery(p,time)
        spec=self.dm[p]
        chosen=None
        for n in (range(len(remaining),-1,-1) if getattr(self,"allow_truncation",True) else [len(remaining)]):
            kept=remaining[:n]
            r=self.evaluator.evaluate(d,kept,d.recovery_node,spec.speed,ready,spec.max_range_km,d.sortie_distance)
            clock=time; prev=d.current_node; windows=True
            for node in kept:
                c=self.instance.get_customer(node)
                clock+=self.matrix.drone_distance(prev,node)/spec.speed
                windows &= c.time_window[0]-EPS<=clock<=c.time_window[1]+EPS
                clock+=c.service_time; prev=node
            if r['feasible'] and windows and r['recovery_time']+spec.recovery_time<=self.horizon+EPS and truck_load+self.empty+r['final_payload']<=self.trucks[p].capacity+EPS:
                chosen=kept; break
        if chosen is None:
            raise ValueError('No feasible recovery forecast')
        if chosen!=remaining:
            removed=self.routes.truncate_active_sortie(p,chosen)
            self.replan_requested.add(p)
            self.truncations.append(dict(pair_id=p,time=time,removed_customers=removed))
        node=self.routes.get_residual_drone_route(p)[1]
        eta=time+self.matrix.drone_distance(d.current_node,node)/spec.speed
        s['flight']=True
        self.schedule(eta,'drone_arrival',p,node)

    def try_recover(self,p,time):
        t,d,s=self.trucks[p],self.drones[p],self.status[p]
        if not d.airborne or s['flight'] or s['moving'] or s['recovery'] or t.current_node!=d.recovery_node or d.current_node!=d.recovery_node:
            return
        pending = s["truck_event"]
        t.validate_load(t.current_load+self.empty+d.current_load)
        if pending:
            t.validate_load(t.current_load+self.empty+d.current_load+pending.load_change)
        payload=d.recover(t.current_node,time)
        s['recovery']=True
        self.schedule(time+self.dm[p].recovery_time,'recovery_end',p,payload)

    def dispatch(self,time,kind,p,data):
        t,d,s=self.trucks[p],self.drones[p],self.status[p]
        if kind=='truck_arrival':
            t.move_to(data,self.matrix.truck_distance(t.current_node,data),self.tm[p].speed)
            self.routes.advance_truck(p,data)
            s['moving']=False
            if not d.airborne and not s['recovery']:
                d.current_node=data; d.current_time=time
            if data==0:
                return
            e=self.service(p,data,time,t)
            s.update(service_done=False,service_end=e.departure_time,truck_event=e)
            self.schedule(e.departure_time,'truck_service_end',p,e)
            self.try_recover(p,time)
        elif kind=='truck_service_end':
            t.update_load(data.load_change); t.current_time=time
            s.update(service_done=True,truck_event=None)
            self.truck_next(p,time)
        elif kind=='launch':
            sortie=self.routes.get_sortie(p,data)
            payload=sum(self.instance.get_customer(c).weight for c in sortie.customers if self.instance.get_customer(c).is_delivery())
            t.validate_load(t.current_load-self.empty-payload)
            d.launch(data,t.current_node,sortie.recovery_node,payload,time)
            self.routes.start_sortie(p,data)
            t.update_load(-self.empty-payload); t.drone_onboard=False; t.current_time=time
            s['moving']=False
            self.truck_next(p,time)
            self.drone_next(p,time)
        elif kind=='drone_arrival':
            d.move_to(data,self.matrix.drone_distance(d.current_node,data),self.dm[p].speed)
            self.routes.advance_drone(p,data)
            s['flight']=False
            if data==d.recovery_node:
                self.try_recover(p,time)
            else:
                e=self.service(p,data,time,d)
                s['flight']=True
                self.schedule(e.departure_time,'drone_service_end',p,e)
        elif kind=='drone_service_end':
            d.perform_service(data.service_duration,data.load_change)
            s['flight']=False
            self.drone_next(p,time)
        elif kind=='recovery_end':
            t.update_load(self.empty+data); t.drone_onboard=True
            t.current_time=time; d.current_time=time
            self.routes.complete_sortie(p)
            s['recovery']=False
            self.truck_next(p,time)

    def run(self,solution,forced_presence=None,reactive=False,allow_truncation=True):
        self.initialize(solution)
        self.reactive=reactive
        self.allow_truncation=allow_truncation
        self.forced=dict(forced_presence or {})
        error=None; time=0.
        try:
            for p in self.trucks: self.truck_next(p,0.)
            while self.events:
                time,_,kind,p,data=heapq.heappop(self.events)
                if time>self.horizon+EPS: raise ValueError('Planning horizon exceeded')
                self.dispatch(time,kind,p,data)
        except ValueError as exc:
            error=str(exc)
        summary=self.execution.summary()
        returned=all(self.routes.get_residual_truck_route(p)==[0] and self.trucks[p].drone_onboard for p in self.trucks)
        complete=returned and summary['pending']==0
        return dict(success=error is None and complete,complete=complete,error=error,total_truck_distance=sum(t.total_distance for t in self.trucks.values()),total_drone_energy=sum(d.total_energy_consumed for d in self.drones.values()),makespan=max([t.current_time for t in self.trucks.values()]+[d.current_time for d in self.drones.values()],default=0.),service_summary=summary,event_history=self.event_history,truncations=self.truncations,deferred_customers=sorted(set().union(*self.routes.deferred_by_pair.values())),returned=returned,replans=self.replans)
