"""Experiment 09: paired FIFO simulation in iteration units. Python 3.9+, stdlib."""
import argparse, csv, json, random, statistics
from pathlib import Path
from itertools import product

UNIT = 12288
POLICIES = ('keep', 'trim', 'ideal')


def simulate(trace, budget, policy):
    capacity = budget * 2**20 // UNIT
    t = width = index = peak = 0
    live = []
    waits = []
    while index < len(trace) or live:
        live = [(offset,end) for offset,end in live if end > t]
        if not live:
            width = 0
            if index == len(trace):
                break
            t = max(t, trace[index][0])
        elif policy == 'trim':
            width = max(t+offset for offset,end in live)
        while index < len(trace) and trace[index][0] <= t:
            arrival, length, count = trace[index]
            candidate = live + [(length-t,t+count)]
            if policy == 'ideal':
                reserve = sum(offset+end-1 for offset,end in candidate)
            else:
                reserve = len(candidate)*(max(width,length)+max(end for _,end in candidate)-t-1)
            if reserve > capacity:
                if not live:
                    raise ValueError('Request exceeds budget even when alone')
                break
            live = candidate
            width = max(width,length)
            waits.append(t-arrival)
            index += 1
        # Retry blocked candidates as remaining generation lengths shrink.
        next_t = min(end for _,end in live)
        if index < len(trace) and trace[index][0] > t:
            next_t = min(next_t,trace[index][0])
        if index < len(trace) and trace[index][0] <= t and policy != "ideal" and trace[index][1] > width:
            next_t = t+1
        width += next_t-t
        used = (sum(next_t-1+offset for offset,end in live) if policy=='ideal'
                else len(live)*(width-1))
        if used > capacity:
            raise AssertionError('Budget exceeded')
        peak = max(peak,used)
        t = next_t
    return waits,t,peak*UNIT/2**20


def save(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--out',default='exp09_results')
    args=p.parse_args()
    if args.seeds<1:
        p.error('seeds must be positive')
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        p.error('Choose a fresh --out directory')
    old=[(0,1024,32),(8,256,32),(16,512,48),(24,128,16),(32,512,16),(32,512,16)]
    checks=[]
    for budget,policy in product([52,66],POLICIES[:2]):
        waits,end,peak=simulate(old,budget,policy)
        expected={(52,'keep'):49.828125,(66,'keep'):62.28515625}.get((budget,policy),49.453125)
        if waits != [0]*5+[8 if budget==52 and policy=='keep' else 0] or end!=64 or peak!=expected:
            raise AssertionError((budget,policy,waits,end,peak))
        checks.append(dict(budget=budget,policy=policy,F_wait=waits[-1],end=end,peak_mib=peak))
    save(out/'replay08.csv',checks)
    print('Experiment 08 replay passed',flush=True)
    traces={}
    for seed in range(args.seeds):
        rng=random.Random(seed)
        traces[seed]=[(rng.choice([128,256,512,1024,2048]),rng.choice([16,32,64,128])) for _ in range(128)]
    (out/'traces.json').write_text(json.dumps(traces))
    trials,summary=[],[]
    for n,gap,budget in product([16,32,64,128],[1,2,4,8,16],range(32,73,4)):
        groups={k:[] for k in POLICIES}
        for seed,values in traces.items():
            trace=[(i*gap,l,c) for i,(l,c) in enumerate(values[:n])]
            for policy in POLICIES:
                waits,end,peak=simulate(trace,budget,policy)
                avg=statistics.mean(waits)
                groups[policy].append(avg)
                trials.append(dict(n=n,gap=gap,budget=budget,seed=seed,policy=policy,
                                   mean_wait=avg,max_wait=max(waits),wait_fraction=sum(w>0 for w in waits)/n,
                                   finish=end,peak_mib=peak,waits=json.dumps(waits)))
        diff=[x-y for x,y in zip(groups['keep'],groups['trim'])]
        summary.append(dict(n=n,gap=gap,budget=budget,
            **{k:statistics.mean(v) for k,v in groups.items()},
            keep_minus_trim=statistics.mean(diff),trim_wins=sum(x>0 for x in diff),
            ties=diff.count(0),trim_losses=sum(x<0 for x in diff)))
    save(out/'trials.csv',trials)
    save(out/'summary.csv',summary)
    print(len(trials),'runs',len(summary),'groups',out.resolve())


if __name__=='__main__':
    main()
