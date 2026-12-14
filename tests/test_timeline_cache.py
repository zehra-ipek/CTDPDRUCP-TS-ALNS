from models import Customer, Depot, Truck, Drone, Instance, VehiclePair, Sortie
from distance import DistanceMatrix
from synchronization import SynchronizationCalculator
from time import perf_counter
from copy import deepcopy

customers = tuple(Customer(i, float(i), 0., 'delivery', 1., (0.,480.), 10., (1.,)*8) for i in range(1,5))
t = Truck(1,.5,100.)
d = Drone(1,1.,9.,12.,500.,1.,1.)
i = Instance(Depot(0,0.,0.),customers,(t,),(d,),1,1.2,1.)
c = SynchronizationCalculator(i,DistanceMatrix(i),None)
p = VehiclePair(1,[0,1,3,4,0],[Sortie(1,1,3,[2])])
for prep in (True,False):
    for overlap in (True,False):
        expected = c._simulate_timeline_uncached(p,t,d,prep,overlap)
        assert c.simulate_timeline(p,t,d,prep,overlap)==expected
        r=c.simulate_timeline(p,t,d,prep,overlap)
        assert r==expected
        r['customer_arrivals'].clear()
        assert c.simulate_timeline(p,t,d,prep,overlap)==expected
q=deepcopy(p); q.truck_route=[0,4,1,3,0]
assert c.simulate_timeline(q,t,d)==c._simulate_timeline_uncached(q,t,d)
q=deepcopy(p); q.sorties[0].customers=[4]; q.truck_route=[0,1,3,2,0]
assert c.simulate_timeline(q,t,d)==c._simulate_timeline_uncached(q,t,d)
c.cache_limit=1;c.clear_timeline_cache()
c.simulate_timeline(p,t,d);c.simulate_timeline(q,t,d)
assert len(c._timeline_cache)==1
c.simulate_timeline(p,t,d);assert c.cache_misses==3
for limit in (0,256):
    c.clear_timeline_cache();c.cache_limit=limit
    start=perf_counter()
    for _ in range(3000): c.simulate_timeline(p,t,d)
    print('limit',limit,'seconds',round(perf_counter()-start,4),'hits',c.cache_hits)
print('TIMELINE CACHE TESTS PASSED')
