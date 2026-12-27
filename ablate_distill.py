"""Distillation ablation. Reproduce only the 10-way CE from the reference MindSpore notebook."""
import sys, argparse
sys.dont_write_bytecode=True
from train_heads import run, Objective, torch
from torch.nn import functional as F

class CrossOnly(Objective):
    def distill(self,a,b):
        logits=F.normalize(a.T,dim=1)@F.normalize(b.T,dim=1).T/self.tau
        return F.cross_entropy(logits,torch.arange(len(logits),device=logits.device))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source')
    p.set_defaults(threads=2,device='cpu',batches=[64],seeds=[42,123,2026])
    run(p.parse_args(),CrossOnly)
