from statistics import mean, pstdev
import math

def summarize(rows):
    if not rows:
        raise ValueError('No trials')
    valid = [r['total_cost'] for r in rows if r['success'] and r['total_cost'] is not None]
    ordered = sorted(valid)
    attempted = sum(r['attempted'] for r in rows)
    return dict(trials=len(rows), complete_trials=len(valid), incomplete_trials=len(rows)-len(valid), mean_cost=mean(valid) if valid else None, std_cost=pstdev(valid) if valid else None, p90_cost=ordered[math.ceil(.9*len(ordered))-1] if valid else None, failure_rate=sum(r['failed'] for r in rows)/attempted if attempted else None, pending_customers=sum(r['pending'] for r in rows), mean_online_seconds=mean(r['online_seconds'] for r in rows), cost_statistics_conditional_on_completion=True)
