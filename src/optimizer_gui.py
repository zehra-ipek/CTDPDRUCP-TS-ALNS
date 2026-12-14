import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import subprocess, sys, threading, queue, json, time, csv
from pathlib import Path
from datetime import datetime

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('CTDPDRUCP Optimizer'); self.geometry('1100x760'); self.proc=None; self.events=queue.Queue(); self.result=None; self.stop_requested=False
        self.instance=tk.StringVar(); self.config=tk.StringVar(); self.algorithm=tk.StringVar(value='ts_alns'); self.seed=tk.StringVar(value='0'); self.quick=tk.BooleanVar(value=True); self.status=tk.StringVar(value='Ready'); self.metrics=tk.StringVar(value='No results yet')
        panel=ttk.Frame(self,padding=12); panel.pack(fill='x')
        for i,(label,var) in enumerate([('Instance JSON',self.instance),('Config JSON',self.config)]):
            ttk.Label(panel,text=label).grid(row=i,column=0,sticky='w'); ttk.Entry(panel,textvariable=var,width=70).grid(row=i,column=1,sticky='ew'); ttk.Button(panel,text='Browse',command=lambda v=var:v.set(filedialog.askopenfilename(filetypes=[('JSON','*.json')]) or v.get())).grid(row=i,column=2)
        panel.columnconfigure(1,weight=1); ttk.Label(panel,text='Algorithm').grid(row=2,column=0); ttk.Combobox(panel,textvariable=self.algorithm,values=['pure_aco','pure_alns','aco_alns','ts_alns'],state='readonly').grid(row=2,column=1,sticky='w'); ttk.Label(panel,text='Seed').grid(row=3,column=0); ttk.Entry(panel,textvariable=self.seed,width=12).grid(row=3,column=1,sticky='w'); ttk.Checkbutton(panel,text='Quick test (not official)',variable=self.quick).grid(row=4,column=1,sticky='w')
        bar=ttk.Frame(self,padding=8); bar.pack(fill='x'); self.runbtn=ttk.Button(bar,text='Run optimization',command=self.run_job); self.runbtn.pack(side='left'); self.stopbtn=ttk.Button(bar,text='Stop',command=self.stop,state='disabled'); self.stopbtn.pack(side='left'); self.exportbtn=ttk.Button(bar,text='Export CSV',command=self.export,state='disabled'); self.exportbtn.pack(side='left'); ttk.Label(bar,textvariable=self.status).pack(side='left',padx=12); self.progress=ttk.Progressbar(bar,mode='indeterminate'); self.progress.pack(side='right'); ttk.Label(self,textvariable=self.metrics,padding=8).pack(fill='x')
        tabs=ttk.Notebook(self); tabs.pack(fill='both',expand=True); self.log=tk.Text(tabs,height=12); tabs.add(self.log,text='Execution log'); self.plot=ttk.Frame(tabs); tabs.add(self.plot,text='Routes'); self.conv=ttk.Frame(tabs); tabs.add(self.conv,text='Convergence'); self.mc=ttk.Frame(tabs); tabs.add(self.mc,text='Stochastic results'); ttk.Button(self.mc,text='Open Monte Carlo summary CSV',command=self.load_mc).pack(anchor='w',padx=10,pady=10); self.mc_plot=ttk.Frame(self.mc); self.mc_plot.pack(fill='both',expand=True); self.tabs=tabs; self.after(100,self.poll); self.protocol('WM_DELETE_WINDOW',self.close)
    def run_job(self):
        if self.proc is not None:return
        try:
            inst=Path(self.instance.get()).resolve(); cfg=Path(self.config.get()).resolve(); seed=int(self.seed.get()); 
            if not (inst.is_file() and cfg.is_file() and inst.suffix.lower()=='.json' and cfg.suffix.lower()=='.json'):
                raise ValueError('Select valid JSON files')
            for path in (inst,cfg):
                if not isinstance(json.loads(path.read_text(encoding='utf-8')),dict):
                    raise ValueError(f'Expected a JSON object: {path.name}')
            self.out=Path(__file__).resolve().parent.parent/'RESULTS'/'GUI'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); self.job_instance=inst
            cmd=[sys.executable,'-u',str(Path(__file__).with_name('optimizer_worker.py')),str(inst),str(cfg),self.algorithm.get(),str(seed),str(self.out)]; cmd+=['--quick'] if self.quick.get() else []
            self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1); self.result=None; self.stop_requested=False; self.stopbtn.config(state='normal'); self.exportbtn.config(state='disabled'); self.status.set('Running'); self.metrics.set('Running...');
            for frame in (self.plot,self.conv):
                for w in frame.winfo_children():w.destroy()
            self.tabs.select(self.log);  self.log.delete('1.0','end'); self.runbtn.config(state='disabled'); self.progress.configure(mode="indeterminate"); self.progress.start(); self.start=time.monotonic(); proc=self.proc
            def read():
                for line in proc.stdout:self.events.put(('log',line))
                self.events.put(('done',proc.wait()))
            threading.Thread(target=read,daemon=True).start()
        except Exception as e:messagebox.showerror('Cannot start',str(e))
    def poll(self):
        while not self.events.empty():
            kind,value=self.events.get()
            if kind=='log':self.log.insert('end',value); self.log.see('end')
            else:
                self.proc=None; self.progress.stop(); self.progress.configure(mode="determinate",maximum=100,value=100 if value==0 and not self.stop_requested else 0); self.runbtn.config(state='normal'); self.stopbtn.config(state='disabled')
                self.status.set('Stopped by user' if self.stop_requested else ('Completed' if value==0 else f'Failed ({value})'))
                self.metrics.set('No completed result' if value else 'Loading result...')
                if value==0 and not self.stop_requested:
                    try:
                        self.result=json.loads((self.out/'result.json').read_text()); r=self.result; improvement=100*(r['initial_cost']-r['final_cost'])/r['initial_cost'] if r['initial_cost'] else 0; self.exportbtn.config(state='normal'); self.metrics.set(f"Initial: {r['initial_cost']:.4f} | Final: {r['final_cost']:.4f} | Solver: {r['elapsed_seconds']:.2f}s | Improvement: {improvement:.2f}% | Feasible: {'Yes' if r['feasible'] else 'No'}"); self.draw(); self.draw_convergence()
                    except Exception as e:self.status.set('Output display error'); self.log.insert('end',f'Output display error: {e}\n')
        if self.proc is not None and not self.stop_requested:self.status.set(f'Running: {time.monotonic()-self.start:.1f}s')
        self.after(100,self.poll)
    def draw(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from data_loader import load_instance,load_solution
        inst=load_instance(self.job_instance); xy={0:(inst.depot.x,inst.depot.y),**{c.customer_id:(c.x,c.y) for c in inst.customers}}
        for w in self.plot.winfo_children():w.destroy()
        fig=Figure(figsize=(9,5));
        for i,(name,title) in enumerate([('initial.json','Initial EFPRC'),('solution.json','Optimized')],1):
            ax=fig.add_subplot(1,2,i); sol=load_solution(self.out/name)
            for pair in sol.vehicle_pairs:
                if not any(n != 0 for n in pair.truck_route) and not pair.sorties:continue
                x,y=zip(*(xy[n] for n in pair.truck_route)); line,=ax.plot(x,y,'o-',color=f'C{(pair.pair_id-1)%10}',label=f'Truck {pair.pair_id}')
                for s in pair.sorties:
                    x,y=zip(*(xy[n] for n in [s.launch_node,*s.customers,s.recovery_node])); ax.plot(x,y,'x--',color=line.get_color())
            ax.scatter(*xy[0],marker='s',color='black'); ax.set_title(title); ax.set_aspect('equal',adjustable='box'); ax.set_xlabel('X coordinate'); ax.set_ylabel('Y coordinate'); ax.grid(alpha=.15); ax.legend(fontsize=8)
        initial=load_solution(self.out/'initial.json'); final=load_solution(self.out/'solution.json')
        def active(sol):return sum(bool(any(n!=0 for n in p.truck_route) or p.sorties) for p in sol.vehicle_pairs)
        self.metrics.set(self.metrics.get()+f' | Active pairs: {active(initial)} -> {active(final)}')
        fig.tight_layout(); canvas=FigureCanvasTkAgg(fig,master=self.plot); canvas.draw(); canvas.get_tk_widget().pack(fill='both',expand=True); self.tabs.select(self.plot)
    def draw_convergence(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        with (self.out/'convergence.csv').open(newline='') as f: rows=list(csv.DictReader(f))
        if not rows: return
        fig=Figure(figsize=(8,5)); ax=fig.add_subplot(111)
        ax.plot([int(r['step']) for r in rows],[float(r['best_cost']) for r in rows],marker='.',label='Best cost')
        current=[r for r in rows if r.get('current_cost') not in ('',None)]
        if current: ax.plot([int(r['step']) for r in current],[float(r['current_cost']) for r in current],alpha=.5,label='Current cost')
        ax.set_xlabel(rows[0]['step_type'].replace('_',' ')); ax.set_ylabel('Cost'); ax.set_title('Recorded optimization history'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
        canvas=FigureCanvasTkAgg(fig,master=self.conv); canvas.draw(); canvas.get_tk_widget().pack(fill='both',expand=True)
    def load_mc(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        path=filedialog.askopenfilename(filetypes=[('CSV','*.csv')])
        if not path:return
        try:
            with open(path,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
            if not rows:raise ValueError('Empty summary')
            fig=Figure(figsize=(9,5)); axes=[fig.add_subplot(121),fig.add_subplot(122)]
            profiles=sorted({r['profile'] for r in rows}); algorithms=sorted({r['algorithm'] for r in rows}); width=.8/len(algorithms)
            for j,a in enumerate(algorithms):
                subset={r['profile']:r for r in rows if r['algorithm']==a}
                for ax,key,scale in zip(axes,['mean_cost','failure_rate'],[1,100]):
                    indices=[i for i,p in enumerate(profiles) if p in subset]; ax.bar([i+(j-(len(algorithms)-1)/2)*width for i in indices],[float(subset[profiles[i]][key])*scale for i in indices],width,label=a)
            for ax,title in zip(axes,['Mean cost','Failure rate (%)']):ax.set_xticks(range(len(profiles)),profiles); ax.set_title(title); ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2)
            fig.suptitle('Saved Monte Carlo summary (not a live simulation)'); fig.tight_layout()
            for w in self.mc_plot.winfo_children():w.destroy()
            canvas=FigureCanvasTkAgg(fig,master=self.mc_plot); canvas.draw(); canvas.get_tk_widget().pack(fill='both',expand=True)
        except Exception as e:messagebox.showerror('Cannot load summary',str(e))
    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.stop_requested=True; self.status.set('Stopping...'); self.stopbtn.config(state='disabled')
            try:self.proc.terminate()
            except ProcessLookupError:pass
    def close(self):
        if self.proc is not None:
            if not messagebox.askyesno('Exit','Stop this GUI optimization?'):return
            self.stop()
        self.destroy()
    def export(self):
        if not self.result:messagebox.showinfo('Export','No completed result');return
        path=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')]);
        if path:
            try:
                with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(self.result));w.writeheader();w.writerow(self.result)
            except OSError as e:messagebox.showerror('Export failed',str(e))
if __name__=='__main__':App().mainloop()
