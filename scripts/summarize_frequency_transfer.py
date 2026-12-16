#!/usr/bin/env python3
"""Paired ablation tables and fixed-query calibration curves, no test tuning."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if not (args.root/'finished.json').exists():raise RuntimeError('All predeclared runs must finish')
    raw=pd.read_csv(args.root/'summary.csv');raw['delta_fbcca_pp']=100*(raw.accuracy-raw.fbcca_accuracy)
    mean=raw.groupby(['protocol','method','dataset','condition'],as_index=False).agg(
        accuracy=('accuracy','mean'),std_across_subject_splits=('accuracy','std'),
        fbcca_accuracy=('fbcca_accuracy','mean'),delta_fbcca_pp=('delta_fbcca_pp','mean'))
    mean.to_csv(args.root/'mean_results.csv',index=False)
    raw=pd.read_csv(args.root/'calibration_summary.csv')
    cal=raw.groupby(['protocol','method','dataset','condition','k'],as_index=False).agg(
        accuracy=('accuracy','mean'),reference_accuracy=('reference_accuracy','mean'),
        fbcca_accuracy=('fbcca_accuracy','mean'),support_trials=('support_trials','first'),
        reference_lambda_min=('reference_lambda','min'))
    cal.to_csv(args.root/'mean_calibration.csv',index=False)
    budget=[]
    for keys,group in cal.groupby(['protocol','method','dataset','condition']):
        ref=group[group.k.eq(2)].iloc[0]
        useful=bool(ref.reference_lambda_min>0 and ref.reference_accuracy-ref.fbcca_accuracy>.01)
        matching=group[group.accuracy>=ref.reference_accuracy-.01].sort_values('k')
        budget.append(dict(zip(['protocol','method','dataset','condition'],keys))|{
            'reference_gain_fbcca_pp':100*(ref.reference_accuracy-ref.fbcca_accuracy),
            'personal_reference_demonstrated_gain':useful,
            'minimum_matching_support_trials':int(matching.iloc[0].support_trials) if useful and len(matching) else None,
            'interpretation':'exploratory mean comparison within1 percentage point; not formal noninferiority'})
    pd.DataFrame(budget).to_csv(args.root/'calibration_budget_match.csv',index=False)
    methods=list(mean.method.unique());datasets=list(mean.dataset.unique())
    for condition in ['clean','gaussian','channel']:
        fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained',sharey=True)
        for ax,dataset in zip(axes.flat,datasets):
            table=cal[(cal.protocol=='multi')&(cal.dataset==dataset)&(cal.condition==condition)]
            for method in methods:
                r=table[table.method.eq(method)].sort_values('k')
                ax.plot(r.support_trials,r.accuracy*100,'o-',label=method,linewidth=1)
            r=table[table.method.eq('reve_candidate')].sort_values('k')
            ax.plot(r.support_trials,r.reference_accuracy*100,'k--',label='Personal template + FBCCA')
            ax.axhline(r.fbcca_accuracy.iloc[0]*100,color='grey',linestyle=':',label='FBCCA zero support')
            ax.set_title(dataset);ax.set_ylim(0,100);ax.set_xlabel('Personal labeled EEG trials');ax.grid(alpha=.2)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncols=4,fontsize=8)
        fig.suptitle(f'{args.root.name} | {condition} | three subject splits; no test selection')
        fig.savefig(args.root/f'calibration_{condition}.png',dpi=160);plt.close(fig)
    print('SUMMARY WRITTEN',args.root,flush=True)


if __name__=='__main__':main()
