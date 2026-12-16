#!/usr/bin/env python3
"""Structural bounds on old cached trials; never tune on new test datasets."""
import argparse
import json
from pathlib import Path
from _bootstrap import add_src_to_path
add_src_to_path()
import numpy as np
import pandas as pd
from cfeg.frequency_adapter import optimistic_gate_bound
from run_decoder_diagnostics import save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--old-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();rows=[]
    for name in ['wang','beta','nakanishi2015','lee2019_ssvep']:
        root=args.old_root/'cache'/name;frame=pd.read_csv(root/'manifest.csv');labels=frame.label.to_numpy()
        frequencies=np.asarray(json.loads((root/'metadata.json').read_text())['frequencies'])
        step=np.diff(np.sort(frequencies)).min()
        for view in ['clean','gaussian','channel']:
            anchor=np.load(root/view/'anchor.npy',mmap_mode='r');evidence=np.load(root/view/'evidence.npy',mmap_mode='r')
            errors=anchor.argmax(1)!=labels;blocked=optimistic_gate_bound(anchor,evidence,labels)
            frequency_error=np.abs(frequencies[anchor.argmax(1)]-frequencies[labels])
            rows.append({'dataset':name,'view':view,'trials':len(labels),'fbcca_accuracy':float((~errors).mean()),
                'errors_cannot_fix_even_under_optimistic_gate_bound':float(blocked[errors].mean()),
                'wrong_trials_mean_absolute_frequency_error_hz':float(frequency_error[errors].mean()),
                'wrong_trials_within_one_frequency_step':float((frequency_error[errors]<=step*1.01).mean())})
    save_json(args.output,{'scope':'All old cached trials, including historical train/validation/test; descriptive architecture bound, not a new held-out result',
        'correction':.5,'interpretation':'An upper bound on what is correctable, not a constructive oracle or guaranteed attainable gain',
        'rows':rows,'unproven_hypotheses':['lossy32-D projection','candidate-independent summaries','source update dilution','synthetic-to-real noise gap']})


if __name__=='__main__':main()
