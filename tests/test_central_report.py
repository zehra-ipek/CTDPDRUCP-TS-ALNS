from tempfile import TemporaryDirectory
from pathlib import Path
from central_report import build, read
from openpyxl import load_workbook
with TemporaryDirectory() as d:
    p=Path(d); runs=p/'runs.csv'; runs.write_text('instance,seed,algorithm,status,initial_cost,final_cost,elapsed_seconds,error\nsmall_8c_1v_seed1,0,aco_alns,success,35,29.294,2,\nsmall_8c_1v_seed1,0,ts_alns,failed,35,,,timeout\n')
    t=build(runs,p/'out'); assert len(t['failed_experiments'][0])==3
    assert len(t['small_instances_benchmark'][0])==2
    assert not read(p/'out/cost_breakdown.csv')
    w=load_workbook(p/'out/final_results.xlsx'); assert len(w.sheetnames)==8; assert w['all_instances_summary']['A2'].value=='small_8c_1v_seed1'
    assert w['report_status']['B3'].value==1
print('CENTRAL REPORT TESTS PASSED')
