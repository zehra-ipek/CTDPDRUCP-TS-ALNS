from test_online_simulator import i,c,m,s,small
from online_simulator import OnlineSimulator
for absent in (7,5,3,8):
    r=OnlineSimulator(i,c,m).run(s,{absent:False},reactive=True)
    assert r['success'],r['error']
    assert r['replans'] and absent in r['service_summary']['failed_customers']
    print('Reactive',absent,[(x['applied'],x['initial_cost'],x['final_cost']) for x in r['replans']])
r=OnlineSimulator(small,c,m).run(s,reactive=True)
assert r['success'],r
assert not r['deferred_customers']
print('Deferred recovery passed')
