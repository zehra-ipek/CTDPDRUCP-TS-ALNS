import csv
import json
from pathlib import Path
from stochastic_metrics import summarize

def export(rows, directory):
    summary = summarize(rows)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'trials.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary
