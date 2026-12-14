import time

def report_progress(name, done, total, started):
    elapsed = time.perf_counter() - started
    eta = elapsed * (total - done) / done
    print(f"{name} | {done}/{total} ({100*done/total:.1f}%) | elapsed {elapsed:.1f}s | ETA ~{eta:.1f}s", flush=True)

