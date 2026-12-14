from config import Config
from tabu_memory import TabuMemory
from tabu_neighborhood import TabuNeighborhood
from models import Solution, VehiclePair

for n in range(1,1001):
    p=Config.ts_parameters(n)
    assert 3 <= p['tenure_min'] <= p['tenure_max'] <= 35
assert Config.ts_parameters(250)['tenure_min']==30
assert Config.ts_parameters(250)['tenure_max']==35
m=TabuMemory(); t=TabuNeighborhood(m)
a=Solution([VehiclePair(1,[0,1,2,3,0],[])],[])
b=Solution([VehiclePair(1,[0,2,1,3,0],[])],[])
moves=t.detect_moves(a,b)
assert moves and all(x['kind']=='arc' for x in moves)
t.register_accepted_moves(moves,1,4)
reverse=t.detect_moves(b,a)
assert not t.check_candidate(reverse,2,11,10,True)['admissible']
assert t.check_candidate(reverse,2,9,10,True)['admissible']
assert not t.check_candidate(reverse,2,9,10,False)['admissible']
print('TS UPGRADE PARAMETER AND ARC TESTS PASSED')
