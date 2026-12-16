#!/usr/bin/env python3
"""Compact, explicitly partial-or-complete HTML and paired tables for v4."""
import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import pandas as pd

PERCENT_METRICS=['accuracy','balanced_accuracy','fbcca_accuracy','subject_mean_accuracy']


def table(frame):
    return frame.to_html(index=False,escape=True)


def aggregate(path,keys):
    raw=pd.read_csv(path)
    columns={c:(c,'mean') for c in PERCENT_METRICS if c in raw}
    for c in ['accuracy','balanced_accuracy']:
        if c in raw:columns[c+'_std']=(c,'std')
    if 'support_trials' in raw:columns['support_trials']=('support_trials','first')
    columns['repetitions']=('seed','nunique')
    mean=raw.groupby(keys,as_index=False).agg(**columns)
    mean.to_csv(path.with_name('mean_'+path.name),index=False)
    display=mean.copy()
    for c in PERCENT_METRICS:
        if c in display:
            if c+'_std' in display:
                display[c]=[f'{100*m:.2f}% ± {100*s:.2f}' if pd.notna(s) else f'{100*m:.2f}%'
                            for m,s in zip(mean[c],mean[c+'_std'])]
                display=display.drop(columns=c+'_std')
            else:display[c]=display[c].map(lambda v:f'{100*v:.2f}%')
    return raw,mean,display


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--exit-code',type=int,default=0)
    args=p.parse_args();parts=[];fits={};links=[]
    for stage in ['ssvep','tasks']:
        root=args.root/stage
        fits[stage]=sum(path.parent.name!='cache' for path in root.glob('*/complete.json'))
        if (root/'summary.csv').exists():
            keys=(['arm'] if stage=='ssvep' else [])+['method','dataset','condition']
            raw,mean,display=aggregate(root/'summary.csv',keys)
            if stage=='ssvep':
                primary=mean[mean.method.eq('reve_candidate')&mean.condition.eq('clean')]
                pivot=primary.pivot(index='dataset',columns='arm',values='accuracy')
                if {'lee6','lee_all'}<=set(pivot.columns):
                    pivot=pivot.dropna();pivot['change_pp']=100*(pivot.lee_all-pivot.lee6)
                    for c in ['lee6','lee_all']:pivot[c]=pivot[c].map(lambda v:f'{100*v:.2f}%')
                    pivot['change_pp']=pivot.change_pp.map(lambda v:f'{v:+.2f}%p')
                    pivot=pivot.reset_index().rename(columns={'dataset':'시험 데이터','lee6':'Lee 학습 6명','lee_all':'Lee 학습 34명','change_pp':'학습 인원 확대 효과'})
                    parts.append('<h2>핵심 비교: 같은 시험 사용자에서 Lee 학습 인원 확대</h2>'+table(pivot))
            else:
                primary=mean[mean.condition.eq('clean')]
                pivot=primary.pivot(index='dataset',columns='method',values='balanced_accuracy')
                for c in pivot:pivot[c]=pivot[c].map(lambda v:f'{100*v:.2f}%')
                pivot=pivot.reset_index().rename(columns={'dataset':'시험 과제','linear_clean':'REVE + 선형 분류기',
                    'adapter_clean':'REVE + 외부 어댑터','adapter_noise':'REVE + 외부 어댑터 + 잡음 학습'})
                parts.append('<h2>핵심 비교: 별도 과제의 보정 없는 성능</h2><p>클래스별 성능을 동일 비중으로 평균한 balanced accuracy다.</p>'+table(pivot))
            parts.append(f'<details><summary>{stage}: 전체 방법·잡음 조건과 반복 표준편차</summary>'+table(display)+'</details>')
            if stage=='ssvep':
                paired=raw.pivot_table(index=['seed','method','dataset','condition'],columns='arm',values='accuracy')
                if {'lee6','lee_all'}<=set(paired.columns):
                    paired=paired.dropna();paired['expansion_change_pp']=100*(paired.lee_all-paired.lee6)
                    paired.to_csv(root/'paired_expansion.csv')
        if (root/'personal_summary.csv').exists():
            keys=(['arm'] if stage=='ssvep' else [])+['method','dataset','condition']+(['strategy'] if stage=='ssvep' else [])+['k']
            _,mean,display=aggregate(root/'personal_summary.csv',keys)
            primary=mean[mean.condition.eq('clean')]
            if stage=='ssvep':
                primary=primary[primary.arm.eq('lee_all')&primary.method.eq('reve_candidate')&
                    (primary.strategy.eq('model_gradient')|(primary.strategy.eq('model')&primary.k.eq(0)))]
                index=['dataset'];metric='accuracy'
            else:
                primary=primary[primary.method.eq('adapter_noise')];index=['dataset'];metric='balanced_accuracy'
            if len(primary):
                pivot=primary.pivot_table(index=index,columns='k',values=metric)
                for c in pivot:pivot[c]=pivot[c].map(lambda v:f'{100*v:.2f}%')
                pivot=pivot.reset_index().rename(columns={'dataset':'시험 데이터',0:'개인 기록 없음',1:'후보당 1개',2:'후보당 2개'})
                parts.append(f'<h2>{stage}: 같은 시험 기록에서 실제 개인 적응</h2>'+table(pivot))
            parts.append(f'<details><summary>{stage}: 개인 보정량 전체 비교와 표준편차</summary>'+table(display)+'</details>')
        for path in root.glob('*/wandb.json'):
            item=json.loads(path.read_text());links.append(f'<li><a href="{html.escape(item["url"],quote=True)}">{html.escape(path.parent.name)}</a></li>')
    expected={'ssvep':18,'tasks':27}
    completed=args.exit_code==0 and all((args.root/stage/'finished.json').exists() and fits[stage]==expected[stage] for stage in expected)
    state={'complete':completed,'exit_code':args.exit_code,'completed_fits':fits,'expected_fits':expected,'updated':datetime.now().astimezone().isoformat()}
    (args.root/'report_status.json').write_text(json.dumps(state,indent=2)+'\n')
    status='전체 완료' if completed else '부분 결과 / 실행 상태 확인 필요'
    content='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calibration transfer v4</title><style>body{font:15px/1.65 system-ui,sans-serif;max-width:1300px;margin:36px auto;padding:0 24px;color:#162136;background:#f7f9fc}h1,h2{line-height:1.25}table{border-collapse:collapse;background:white;font-size:13px;display:block;overflow:auto;margin:16px 0 32px}td,th{padding:8px 12px;border-bottom:1px solid #dfe5ef;white-space:nowrap;text-align:right}th{background:#eaf0f8;position:sticky;top:0}details{margin:24px 0}summary{cursor:pointer;font-weight:650}.notice{background:#fff3d5;padding:16px;border-radius:12px}a{color:#285fc5}</style>'''
    content+=f'<h1>새 사용자 보정량 감소 후속 실험</h1><p>{status} · {html.escape(state["updated"])}</p>'
    content+=f'<p>완료 학습: SSVEP {fits["ssvep"]}/18 · 별도 과제 {fits["tasks"]}/27</p>'
    content+='<p>백본은 사전학습 REVE로 고정. SSVEP는 Lee 학습 사용자 6명과 전체 학습 분리의 34명을 동일한 시험 사용자에서 비교한다. 54명 중 시험 10명·예약 검증 10명은 학습에서 제외한다. 모델 선택은 Wang·BETA 검증 사용자만 사용한다. 별도 과제는 선형 분류기, 외부 어댑터, 잡음 학습을 비교한다.</p>'
    content+='<div class="notice">개인 보정 0·1·2개는 정답 후보당 기록 수다. 모든 보정량은 같은 예약 시험 기록을 사용한다. 전체 시험 표와 개인 보정 표는 시험 분모가 다르다. SSVEP 반복은 사용자 분리도 바뀌지만 별도 과제 반복은 고정 분리에서 초기값만 바뀐다. 결측 채널 처리와 Lee 사용자 분리가 달라져 과거 v3 수치와 직접 상승·하락을 비교하지 않는다. 인위적 잡음 개선은 실제 접촉 잡음이나 전극 설치 시간 감소의 입증이 아니며, 이전에 살펴본 시험 자료의 후속 결과는 탐색적이다.</div>'
    content+=''.join(parts)+'<details><summary>W&amp;B 실행</summary><ul>'+''.join(links)+'</ul></details></html>'
    (args.root/'report.html').write_text(content)
    if completed:(args.root/'finished.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
