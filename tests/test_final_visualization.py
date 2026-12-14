from tempfile import TemporaryDirectory
from pathlib import Path
from final_visualization import build
with TemporaryDirectory() as d:
    p=Path(d); (p/'algorithm_summary.csv').write_text('algorithm,mean_cost,mean_seconds\naco_alns,30,5\nts_alns,31,3\n'); s=p/'stochastic'/'A'; s.mkdir(parents=True); (s/'trials.csv').write_text('success,total_cost,recourse_cost,attempted,failed\nTrue,32,2,10,1\nFalse,,3,5,2\n'); m=build(p,p/'figures',stochastic=p/'stochastic');
    for k in ('cost_comparison','runtime_comparison','cdf','recourse_cost','failure_rate'):
        assert m[k]=='created'; assert (p/'figures'/f'{k}.png').stat().st_size>0; assert (p/'figures'/f'{k}.pdf').stat().st_size>0
    assert m['convergence']!='created'
print('VISUALIZATION SMOKE TEST PASSED')
