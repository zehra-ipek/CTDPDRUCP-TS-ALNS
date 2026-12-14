"""Consolidate existing experiment outputs; never run an optimizer."""
import argparse, csv, math, re
from pathlib import Path
from comparison_analysis import analyse
from gurobi_benchmark import report, key, REF

def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def build(runs, output, stochastic=(), costs=None):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    rows=read(runs)
    if not rows: raise ValueError('No batch records')
    if any(r['status'] not in ('success','failed') for r in rows): raise ValueError('Unknown run status')
    details, summary=analyse(rows)
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    tables={}
    def add(name, data, fields=None):
        fields=fields or list(dict.fromkeys(k for r in data for k in r))
        tables[name]=(data,fields); write(out/(name+'.csv'),data,fields)
    add('all_instances_summary',details)
    add('algorithm_summary',summary)
    eligible=any(key(r['instance']) in REF and r['algorithm'] in ('aco_alns','ts_alns') for r in rows)
    bench=report(runs,out/'small_instances_benchmark.csv') if eligible else []
    add('small_instances_benchmark',bench,list(bench[0]) if bench else ['instance','seed','algorithm','run_status','gurobi_objective','gurobi_status','final_cost','signed_reference_deviation_percent','model_equivalence_verified'])
    st=[]; seen=set()
    for path in stochastic:
        for r in read(path):
            ident=(str(Path(path).resolve()),r['profile'],r['strategy'],r['seed'])
            if ident in seen: raise ValueError('Duplicate stochastic record')
            seen.add(ident); st.append(dict(r,source_file=str(path)))
    add('stochastic_montecarlo_results',st,list(dict.fromkeys(k for r in st for k in r)) or ['profile','strategy','status','seed','trials','mean_cost','std_cost','p90_cost','failure_rate','source_file'])
    add('runtime_summary',[{k:r[k] for k in ('instance','seed','algorithm','status','elapsed_seconds')} for r in details])
    errors={(r['instance'],int(r['seed']),r['algorithm']):r.get('error','') for r in rows}
    bad=[dict(instance=r['instance'],seed=r['seed'],algorithm=r['algorithm'],status=r['status'],error=errors.get((r['instance'],r['seed'],r['algorithm']),'No recorded run')) for r in details if r['status']!='success']
    add('failed_experiments',bad,['instance','seed','algorithm','status','error'])
    # Batch v50 does not save cost components. Import only explicit records.
    components=read(costs) if costs else []
    add('cost_breakdown',components,list(components[0]) if components else ['instance','seed','algorithm','z_fixed','z_truck','z_drone','z_fail_expected','z_total'])
    notes=[dict(item='Batch source',value=str(runs)),dict(item='Observed instance count',value=len({r['instance'] for r in rows})),dict(item='Expected official instances',value=57),dict(item='Benchmark model equivalence',value='Not verified'),dict(item='Cost breakdown',value='Imported; not independently validated' if costs else 'Unavailable: batch v50 does not export components'),dict(item='Stochastic coverage',value='Imported summaries only' if st else 'Not supplied'),dict(item='Missing runs',value='Only observed instance/seed groups checked; entirely absent groups not enumerated'),dict(item='Means',value='Paired complete groups only; stochastic costs conditional on completion')]
    add('report_status',notes)
    wb=Workbook(); wb.remove(wb.active)
    def cell_value(v,k):
        if v is None or v=='': return None
        if isinstance(v,(int,float,bool)): return v
        if k not in ('instance','algorithm','status','run_status','profile','strategy','source_file','error','item','value','gurobi_status'):
            try:
                n=float(v)
                if math.isfinite(n): return n
            except (ValueError,TypeError): pass
        return "'"+v if v.startswith(('=','+','-','@')) else v
    for name,(data,fields) in tables.items():
        ws=wb.create_sheet(name[:31]); ws.append(fields); ws.freeze_panes='A2'; ws.sheet_view.showGridLines=False
        for r in data: ws.append([cell_value(r.get(k),k) for k in fields])
        for c in ws[1]: c.fill=PatternFill('solid',fgColor='17365D'); c.font=Font(color='FFFFFF',bold=True); c.alignment=Alignment(wrap_text=True)
        ws.row_dimensions[1].height=32; ws.auto_filter.ref=ws.dimensions
        for j,k in enumerate(fields,1):
            ws.column_dimensions[get_column_letter(j)].width=min(55,max(15,len(k)+2,max((len(str(r.get(k,''))) for r in data),default=0)+2))
            for col in ws.iter_cols(min_col=j,max_col=j,min_row=2):
                for c in col:
                    if isinstance(c.value,float): c.number_format='0.0000' if k!='failure_rate' else '0.00%'
                    c.font=Font(color='008060')
    wb.active=wb.sheetnames.index('report_status'); wb.save(out/'final_results.xlsx')
    return tables

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',required=True); p.add_argument('--output',required=True); p.add_argument('--stochastic',nargs='*',default=[]); p.add_argument('--costs'); a=p.parse_args(); build(a.runs,a.output,a.stochastic,a.costs); print('Reports saved:',a.output)
