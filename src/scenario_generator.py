"""Customer-keyed common random numbers, independent of visit order."""
import hashlib

def customer_uniform(seed, trial, customer_id):
    if trial < 0:
        raise ValueError('trial must be nonnegative')
    key = f'{int(seed)}:{int(trial)}:{int(customer_id)}'.encode('ascii')
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 11
    return bits / 2**53

PROFILES = ('deterministic', 'discrete_absence', 'low_variance', 'high_variance', 'bimodal')

def generate_profile(instance, profile, profile_seed=0):
    """Freeze eight CAP buckets per customer; separate hash domain from CRN."""
    from dataclasses import replace
    import random
    if profile not in PROFILES:
        raise ValueError('Unknown profile')
    customers = []
    for c in instance.customers:
        rng = random.Random(int.from_bytes(hashlib.sha256(f'CAP:{profile_seed}:{profile}:{c.customer_id}'.encode()).digest(), 'big'))
        values = []
        for _ in range(8):
            if profile == 'deterministic': p = 1.0
            elif profile == 'discrete_absence': p = float(rng.random() < .75)
            elif profile == 'low_variance': p = rng.uniform(.70,.90)
            elif profile == 'high_variance': p = rng.uniform(.30,.70)
            else: p = rng.uniform(.05,.15) if rng.random() < .5 else rng.uniform(.85,.95)
            values.append(p)
        customers.append(replace(c, home_probabilities=tuple(values)))
    return replace(instance, customers=tuple(customers))
