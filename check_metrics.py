"""Check the reported summary statistics. No model or external files are needed."""
from pathlib import Path
import csv, statistics, math
root=Path(__file__).resolve().parent
def read(name):
    with (root/'metrics'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def expect(value,expected,key):
    if not math.isclose(float(value),expected,abs_tol=1e-10,rel_tol=0):
        raise ValueError(f'{key}: {value} != {expected}')
def main():
    gpu=read('tiny200_seeds.csv')
    rows=read('tiny200.csv')
    if len(gpu)!=12 or [r['method'] for r in rows]!=['image','single','seven','trained']:
        raise ValueError('Expected four methods and 12 measurements')
    for r in rows:
        group=[g for g in gpu if g['method']==r['method']]
        if sorted(int(g['seed']) for g in group)!=[42,123,2026]:
            raise ValueError('Check seed order or missing rows')
        for g in group:expect(g['ACC'],int(g['correct'])/10000,g['method'])
        for key in ['ACC','NMI','ARI']:
            scores=[float(g[key]) for g in group]
            expect(r[key+'_mean'],statistics.mean(scores),key)
            expect(r[key+'_sd'],statistics.stdev(scores),key+'_sd')
    cifar=read('cifar10.csv')
    changes=read('batch_changes.csv')
    if [int(r['seed']) for r in changes] != [42,123,2026]:
        raise ValueError('Expected three paired runs')
    for record in changes:
        c={k:int(v) for k,v in record.items()}
        expect(c['changed'],c['gained']+c['lost']+c['switched'],'changed')
        expect(c['net'],c['gained']-c['lost'],'net')
        expect(c['net'],c['correct512']-c['correct64'],'paired difference')
    for batch in ['64','512']:
        rates=[int(r['correct'+batch])/10000 for r in changes]
        summary=next(r for r in cifar if r['method']=='epoch20' and r['batch']==batch)
        expect(summary['ACC'],statistics.mean(rates),'mean accuracy')
        expect(summary['ACC_sd'],statistics.stdev(rates),'accuracy standard deviation')
    cpu=[next(r for r in cifar if (r['method'],r['batch'])==k) for k in [('baseline','0'),('tac','0'),('epoch20','512')]]
    tbl=[l for l in (root/'README.md').read_text(encoding='utf-8').splitlines() if l.startswith(('| CIFAR-10 |','| Tiny ImageNet-200 |'))]
    if len(tbl)!=7:raise ValueError('README table missing')
    for i,(r,line) in enumerate(zip(cpu+rows,tbl)):
        for k,val in zip(('ACC','NMI','ARI'),line.strip('|').split('|')[-3:]):
            expect(val,round(100*float(r[k if i<3 else k+'_mean']),2),k)
    print('PASS: 3 paired CIFAR-10 runs, 12 Tiny ImageNet scores, four means and sample SDs per metric, 7 README rows.')
if __name__=='__main__':main()
