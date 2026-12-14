import csv, tempfile
from pathlib import Path
from gurobi_benchmark import REF, key, report
assert len(REF)==21
assert sum(r[1]=='Opt' for r in REF.values())==5
assert key('small_20c_2v_seed3')=='20c-2v-m'
assert key('large_250c_15v_seed3') is None
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'runs.csv'
    p.write_text('instance,seed,algorithm,status,final_cost,elapsed_seconds,error\nsmall_8c_1v_seed1,0,aco_alns,success,29.294,1,\nsmall_10c_1v_seed3,0,ts_alns,success,31.222,2,\nsmall_10c_1v_seed3,1,ts_alns,failed,,,error\n')
    r=report(p,Path(d)/'out.csv')
    assert r[0]['signed_reference_deviation_percent']==0
    assert r[1]['signed_reference_deviation_percent']<0 and r[1]['gurobi_status']=='Fea'
    assert r[2]['signed_reference_deviation_percent'] is None
    assert not any(x['model_equivalence_verified'] for x in r)
print('GUROBI BENCHMARK TESTS PASSED')
