from copy import deepcopy
from models import Solution, VehiclePair, Sortie

def test():
    shared = [1, 2]
    s = Solution([VehiclePair(1, [0, 3, 4, 0], [Sortie(0, 3, 4, shared), Sortie(1, 3, 4, shared)])], [])
    s.extra = {'self': s}
    c = deepcopy(s)
    assert c == s and c is not s
    assert c.extra['self'] is c
    assert c.vehicle_pairs[0].sorties[0].customers is c.vehicle_pairs[0].sorties[1].customers
    c.vehicle_pairs[0].sorties[0].customers.append(99)
    c.vehicle_pairs[0].truck_route.append(99)
    c.unserved_customers.append(99)
    assert shared == [1, 2] and 99 not in s.vehicle_pairs[0].truck_route and not s.unserved_customers
    print('DEEPCOPY ISOLATION AND ALIAS TESTS PASSED')

if __name__ == '__main__':
    test()
