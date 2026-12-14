from comparison_analysis import analyse, ALGORITHMS
rows=[dict(instance='test',seed=0,algorithm=a,status='success',initial_cost=100,final_cost=80+i,elapsed_seconds=10+i) for i,a in enumerate(ALGORITHMS)]
d,s=analyse(rows)
assert len(d)==4 and s[0]['best_count']==1
assert abs(d[0]['improvement_pct']-20)<1e-9
assert abs(d[3]['gap_vs_aco_pct']-100/82)<1e-9
assert analyse(rows[:-1])[1][0]['complete_groups']==0
assert analyse(rows[:-1])[1][3]['missing']==1
try: analyse(rows+rows[:1])
except ValueError: pass
else: raise AssertionError('duplicate accepted')
try: analyse(rows[:-1]+[dict(rows[-1],initial_cost=101)])
except ValueError: pass
else: raise AssertionError('unequal start accepted')
print('COMPARISON ANALYSIS TESTS PASSED')
