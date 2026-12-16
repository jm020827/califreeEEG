#!/usr/bin/env python3
"""Export final paired accuracy tables and a scientific comparison figure."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if not (args.root/'adapter_finished.json').is_file():
        raise RuntimeError('Plot only the complete experiment, not partial seed averages')
    table = pd.read_csv(args.root/'adapter_summary.csv')
    columns = ['protocol','dataset','method','condition']
    mean = table.groupby(columns)[['accuracy','fbcca_accuracy']].mean().reset_index()
    mean.to_csv(args.root/'mean_accuracy.csv', index=False)
    pivot = table.pivot(index=['protocol','dataset','condition','seed'], columns='method', values='accuracy')
    pivot['noise_minus_clean_pp'] = 100*(pivot.C4_noise_mix-pivot.C4_clean)
    pivot.reset_index().to_csv(args.root/'paired_augmentation_changes.csv', index=False)
    pairs = [('pooled','beta','Mixed training / held-out BETA'),
             ('pooled','wang','Mixed training / held-out Wang'),
             ('wang_to_beta','beta','Wang training / all BETA')]
    views = ['clean','noise10','noise0']
    x = np.arange(3)
    fig, axes = plt.subplots(1,3,figsize=(13,4.3),sharey=True,layout='constrained')
    for ax, (protocol,dataset,title) in zip(axes,pairs):
        subset = mean[(mean.protocol==protocol)&(mean.dataset==dataset)]
        anchor = subset.groupby('condition').fbcca_accuracy.mean().reindex(views).to_numpy()*100
        clean = subset[subset.method.eq('C4_clean')].set_index('condition').accuracy.reindex(views).to_numpy()*100
        noise = subset[subset.method.eq('C4_noise_mix')].set_index('condition').accuracy.reindex(views).to_numpy()*100
        for offset, values, label, color in [(-.24,anchor,'FBCCA','#8293a5'),
                    (0,clean,'REVE adapter / clean training','#4263eb'),
                    (.24,noise,'REVE adapter / noise training','#119c82')]:
            bars = ax.bar(x+offset,values,width=.23,label=label,color=color)
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
        ax.set_title(title,fontsize=10)
        ax.set_xticks(x,['Original EEG','Noise 10 dB','Noise 0 dB'])
        ax.tick_params(axis='x',labelsize=9)
        ax.set_ylim(0,100)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Test accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=3,frameon=False,fontsize=9)
    fig.suptitle('Frozen pretrained REVE + 2,344-parameter adapter | Mean of 3 subject splits',fontsize=12)
    fig.savefig(args.root/'test_accuracy.png',dpi=180)
    fig.savefig(args.root/'test_accuracy.pdf')
    plt.close(fig)
    print(mean.pivot(index=['protocol','dataset','method'],columns='condition',values='accuracy').mul(100).round(2).to_string())
    print(pivot.groupby(['protocol','dataset','condition']).noise_minus_clean_pp.mean().round(2).to_string())


if __name__ == '__main__':
    main()
