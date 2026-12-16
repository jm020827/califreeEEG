#!/usr/bin/env python3
"""Export complete calibration budgets and per-dataset comparison figures."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if not (args.root/'finished.json').exists(): raise RuntimeError('Do not summarize incomplete seed sets')
    raw=pd.read_csv(args.root/'calibration_summary.csv')
    keys=['protocol','method','dataset','condition','k']
    mean=raw.groupby(keys,as_index=False).agg(accuracy=('accuracy','mean'),reference_accuracy=('reference_accuracy','mean'),
        fbcca_accuracy=('fbcca_accuracy','mean'),support_trials=('support_trials','first'),
        reference_lambda_min=('reference_lambda','min'))
    mean.to_csv(args.root/'mean_calibration.csv',index=False)
    rows=[]
    for identity,group in mean.groupby(keys[:-1]):
        group=group.sort_values('k'); reference=group[group.k.eq(2)].iloc[0]
        reference_benefit=reference.reference_accuracy-reference.fbcca_accuracy
        useful_reference=reference.reference_lambda_min>0 and reference_benefit>.01
        matches=group[group.accuracy>=reference.reference_accuracy-.01]
        rows.append(dict(zip(keys[:-1],identity))|{'reference_k2_accuracy':reference.reference_accuracy,
            'reference_gain_fbcca_pp':100*reference_benefit,'personal_reference_demonstrated_gain':bool(useful_reference),
            'minimum_matching_support_trials':int(matches.iloc[0].support_trials) if useful_reference and len(matches) else None,
            'interpretation':'exploratory point estimate, not formal noninferiority' if useful_reference else 'no evidence of reduced calibration from this reference'})
    pd.DataFrame(rows).to_csv(args.root/'calibration_budget_match.csv',index=False)
    methods=['quality_aug','reve_aug','reve_consistency']
    colors=['#8595a6','#4263eb','#119c82']
    for condition in ['clean','gaussian','channel']:
        fig,axes=plt.subplots(1,4,figsize=(14,4.3),sharey=True,layout='constrained')
        for ax,dataset in zip(axes,['wang','beta','nakanishi2015','lee2019_ssvep']):
            table=mean[(mean.protocol=='multi_train')&(mean.dataset==dataset)&(mean.condition==condition)]
            for method,color in zip(methods,colors):
                values=table[table.method.eq(method)].sort_values('k')
                ax.plot(values.support_trials,100*values.accuracy,'o-',label=method,color=color)
            reference=table[table.method.eq('reve_aug')].sort_values('k')
            ax.plot(reference.support_trials,100*reference.reference_accuracy,'s--',label='Personal template CCA + FBCCA',color='#b46b16')
            ax.axhline(100*reference.fbcca_accuracy.iloc[0],ls=':',color='#4d4d4d',label='FBCCA / no personal data')
            ax.set_title(dataset,fontsize=10); ax.set_xlabel('Labeled trials per new user')
            ax.set_xticks(reference.support_trials); ax.set_ylim(0,100); ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        axes[0].set_ylabel('Fixed-query accuracy (%)')
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=8,frameon=False)
        fig.suptitle(f'Multisource training / {condition} | Mean of 3 subject splits',fontsize=12)
        fig.savefig(args.root/f'calibration_{condition}.png',dpi=180)
        fig.savefig(args.root/f'calibration_{condition}.pdf'); plt.close(fig)
    print(mean.to_string(index=False))


if __name__=='__main__': main()
