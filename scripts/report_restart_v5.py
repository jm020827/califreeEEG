#!/usr/bin/env python3
"""Publish actual completed comparisons; no predicted/placeholder accuracies."""
from __future__ import annotations
import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from build_research_history import table,figure,EXTRA_CSS

LABELS={'R0_reve_linear':'REVE 선형 분류기','R1_reve_adapter':'REVE + 어댑터',
        'R2_reve_noise':'어댑터 + 잡음 학습','R3_reve_noise_consistency':'잡음 학습 + 일관성',
        'B0_raw_supervised':'EEG 전용 모델 / 일반 학습','B1_raw_episodic':'EEG 전용 모델 / 사용자별 적응 학습'}
SHORT=['REVE linear','REVE adapter','+ noise','+ consistency','Raw supervised','Raw episodic']
COLORS=['#8c929d','#9e8dc5','#7e72ae','#6550a6','#4e9198','#227e99']
DEFAULT_TEMPLATE=Path('/home/jm020827/.codex/plugins/cache/SNUPI/r3-skills/1.17.4+codex.20261129114209/skills/html-viz/assets/template.html')


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return {}


def wearable_section(root,output):
    """Keep the independent 12-class real-condition experiment separate."""
    labels={'no_condition':'조건 정보 없음','electrode_type':'전극 종류 입력',
            'type_impedance':'전극 종류 + 임피던스 / 탐색 조건'}
    state=read(root/'execution_corrected/status.json');progress=read(root/'progress.json')
    complete=read(root/'finished.json').get('complete',False)
    stage='모든 평가 완료' if complete else str(progress.get('stage','준비'))
    if not complete and state.get('state')=='running':
        for seed in [42,123,456]:
            reference=root/f'reference_s{seed}'
            if reference.exists() and not (reference/'complete.json').exists():
                stage=f'seed {seed} / FBCCA 및 개인 템플릿 기준 계산'
    results=[];personal=[];rows=[];count=0
    for mode,label in labels.items():
        n=0;links=[]
        for seed in [42,123,456]:
            folder=root/f'{mode}_s{seed}';done=read(folder/'complete.json')
            if done:n+=1;results.extend(done['results']);personal.extend(done['personal'])
            tracking=read(folder/'wandb.json')
            if tracking:links.append(f'<a href="{escape(tracking["url"])}">s{seed}</a>')
        count+=n;rows.append([label,f'{n}/3',' / '.join(links) or '대기'])
    body=f'''<h2 id="wearable">실제 전극 조건을 이용한 후속 실험</h2>
<p>위 40개 후보 실험과 별개로, 102명의 건식 및 습식 전극 EEG 전체를 약 0.97GB 내려받아 원본 체크섬을 확인했다. 이 자료는 12개 후보를 분류한다. 두 자료의 정확도를 직접 비교하지 않는다. V5 이후 같은 GPU 5에서 순서대로 실행하는 별도 실험이다.</p>
<p>고정 REVE에 같은 외부 어댑터와 조건별 gate를 붙이고, 입력 정보만 바꾼다. 원래 계획의 조건 적응 가설을 단순하게 검증하는 비교이며 초기 latent 모듈 전체의 재현은 아니다. 참가자는 학습 62명, 검증 20명, 시험 20명으로 분리하고 건식 및 습식 기록을 같은 쪽에 둔다.</p>
<p>시험까지 완료: <strong>{count}/9</strong>. 작업 상태: {escape(str(state.get('state','대기')))}. 현재 단계: {escape(stage)}.</p>
{table(['입력 조건','시험까지 완료','W&B'],rows)}
<div class="callout warn"><div class="callout-title">전극 순서 검증과 임피던스 해석 제한</div>
<p>EEG 원본 순서는 대학 공식 설명서의 건식 → 습식을 따른다. 자극 주파수의 원본 문자 순서는 고정한 소스 사용자 5명의 신호에서 확인했다. 임피던스 설명서에는 반대 순서가 적혀 있으나 실제 원본의 두 축 평균은 261.6749 및 19.6317kΩ으로 논문의 건식 및 습식 평균과 일치한다. 현재 같은 원본 축끼리 연결하는 선택은 저자가 확인한 정정이 아니다. 임피던스를 쓰는 결과는 이 정렬 가정을 포함한 탐색 결과로만 해석한다. 조건 없음과 전극 종류 입력 비교는 임피던스 정렬에 의존하지 않는다.</p></div>'''
    full=pd.DataFrame(results)
    if not full.empty:
        rows=[]
        for mode,label in labels.items():
            row=[label]
            for electrode in ['wet','dry']:
                g=full[(full['mode']==mode)&(full.electrode_type==electrode)]
                row.append(f'{g.accuracy.mean()*100:.2f}% (n={len(g)})' if len(g) else '미완료')
            rows.append(row)
        for electrode in ['wet','dry']:
            g=full[full.electrode_type==electrode].drop_duplicates('seed')
            if len(g):
                rows.append([f'FBCCA / {electrode}',f'{g.fbcca_accuracy.mean()*100:.2f}%' if electrode=='wet' else '—',
                             f'{g.fbcca_accuracy.mean()*100:.2f}%' if electrode=='dry' else '—'])
        body+=table(['실제 조건 / 개인 보정 없는 시험','습식','건식'],rows)
        changes=[]
        for before,after,name in [('no_condition','electrode_type','전극 종류 추가'),
                                  ('electrode_type','type_impedance','임피던스 추가 / 탐색')]:
            paired=full[full['mode']==before].merge(full[full['mode']==after],on=['seed','electrode_type'],suffixes=('_before','_after'))
            for electrode,g in paired.groupby('electrode_type'):
                changes.append([name,'습식' if electrode=='wet' else '건식',
                                f'{(g.accuracy_after-g.accuracy_before).mean()*100:+.2f}%p',len(g)])
        body+=table(['조건 정보 변경','시험 전극','같은 반복의 평균 변화','완료 비교 쌍'],changes)
        if complete:
            dry=full[full.electrode_type=='dry']
            a=dry[dry['mode']=='no_condition'].accuracy.mean()*100
            b=dry[dry['mode']=='electrode_type'].accuracy.mean()*100
            c=dry[dry['mode']=='type_impedance'].accuracy.mean()*100
            baseline=dry.drop_duplicates('seed').fbcca_accuracy.mean()*100
            body+=f'''<div class="callout warn"><div class="callout-title">완료 후 판단</div><p>건식 시험에서 조건 없음 {a:.2f}%, 전극 종류 입력 {b:.2f}%, 임피던스까지 입력 {c:.2f}%였다. 조건 정보의 평균 개선은 작으며 무보정 FBCCA {baseline:.2f}%보다 낮다. 현재 구조와 학습 예산에서는 조건 입력만으로 실용적인 보정 감소를 입증하지 못했다. 임피던스 조건에는 위 정렬 가정이 포함된다.</p></div>'''
    curves=pd.DataFrame(personal)
    if not curves.empty:
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
        for ax,profile,title in zip(axes,['self_wet','self_dry','wet_to_dry'],['Wet support / Wet query','Dry support / Dry query','Wet support / Dry query']):
            for i,(mode,label) in enumerate(labels.items()):
                g=curves[(curves['mode']==mode)&(curves.profile==profile)]
                if len(g):
                    means=g.groupby('budget').accuracy.mean()*100
                    ax.plot(means.index,means.values,'o-',color=COLORS[i+2],label=['No condition','Type','Type + impedance'][i],ms=3)
            reference=[]
            for path in root.glob('reference_s*/test.csv'):
                f=pd.read_csv(path);f=f[f.profile==profile]
                if len(f):reference.append(f.groupby('budget').accuracy.mean())
            if reference:
                means=pd.concat(reference,axis=1).mean(1)*100
                ax.plot(means.index,means.values,'s--',color='#68727e',label='FBCCA/template',ms=3)
            ax.set(title=title,xticks=[0,5,12,24],ylim=(0,100),xlabel='Total personal labeled trials',ylabel='Accuracy (%)')
            ax.legend(fontsize=7,frameon=False,loc='lower right')
        body+=figure(fig,'v5-wearable-calibration',output,'별도 12후보 실험의 개인별 보정 곡선. 1~2블록을 보정용으로 예약하고 3~10블록의 같은 기록을 시험한다. Wet support / Dry query는 이전 습식 정답을 쓰므로 새 건식 정답 0개여도 개인 정답 전체가 0개라는 뜻은 아니다. 반복이 끝난 조건만 표시한다.')
        rows=[]
        for mode,label in labels.items():
            g=curves[(curves['mode']==mode)&(curves.profile=='wet_to_dry')]
            row=[label]
            for budget in [0,5,12,24]:
                q=g[g.budget==budget];row.append(f'{q.accuracy.mean()*100:.2f}%' if len(q) else '미완료')
            rows.append(row)
        body+=table(['습식 보정 / 건식 시험','개인 정답 0개','5개','12개','24개'],rows)
        if complete:
            dry=curves[(curves['mode']=='type_impedance')&(curves.profile=='self_dry')]
            zero=dry[dry.budget==0].accuracy.mean()*100
            adapted=dry[dry.budget==24].accuracy.mean()*100
            cross=curves[(curves['mode']=='type_impedance')&(curves.profile=='wet_to_dry')&(curves.budget==24)].accuracy.mean()*100
            body+=f'<p>같은 건식 시험 기록에서 임피던스 조건은 보정 예산 0개 {zero:.2f}%에서 건식 정답 24개 {adapted:.2f}%로 바뀌었다. 이전 습식 정답 24개를 제공한 조건은 {cross:.2f}%였다. 이 차이는 전체 시험 표와 분모가 다르다. 검증에서 무변경이 선택되면 제공 가능한 예산이 있어도 정답 기록을 사용하지 않으며, 5개 예산에서는 모든 방법과 반복에서 무변경이 선택됐다.</p>'
    body+='''<p>건식과 습식은 동시에 측정한 원본 및 잡음 쌍이 아니다. 둘 모두 소스 학습에 포함되므로 처음 보는 전극 종류의 시험도 아니다. 습식→건식은 실제 착용 순서를 확인하지 않은 오프라인 전극 간 전이 평가다. 과거 습식 기록 재사용으로 해석하려면 습식을 먼저 착용한 참여자인지 추가로 확인해야 한다. 전극 재착용 여부는 알 수 없으며 설치 시간 단축이나 자유로운 접촉 불량 해결을 입증하지 않는다. 임피던스 측정 자체의 비용과 REVE 사전학습 자료의 중복 여부도 확인되지 않았다.</p>
<p class="caption">원자료: <a href="https://figshare.com/articles/dataset/An_Open_Dataset_for_Wearable_SSVEP-Based_Brain-Computer_Interfaces/13560281">Figshare 공개 데이터</a>. EEG 축 순서: <a href="https://bci.med.tsinghua.edu.cn/upload/zhufangkun/Readme.pdf">대학 공식 배포 설명서</a>. 임피던스 평균: <a href="https://www.mdpi.com/1424-8220/21/4/1256">원 논문 3.5절</a>. 근거 파일은 input_mapping_resolution.json, processed/input_audit.json, split.csv, personal_selection.json과 각 실행의 complete.json이다.</p>'''
    return body


def build(root,output):
    results=[];personal=[];status=[]
    for method,label in LABELS.items():
        completed=0;links=[];trained=0
        for seed in [42,123,456]:
            folder=root/f'{method}_s{seed}';done=read(folder/'complete.json')
            if done:
                completed+=1;results.extend(done['results']);personal.extend(done['personal'])
            if (folder/'training_complete.json').exists():trained+=1
            tracking=read(folder/'wandb.json')
            if tracking:links.append(f'<a href="{escape(tracking["url"])}">s{seed}</a>')
        status.append([f'{label}<small class="method-id">{method}</small>',f'{completed}/3',
                       f'{trained}/3',' / '.join(links) or '대기'])
    full=pd.DataFrame(results);curves=pd.DataFrame(personal)
    count=sum(int(row[1].split('/')[0]) for row in status)
    finished=read(root/'finished.json').get('complete',False)
    execution=read(root/'execution_shared/status.json')
    timestamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    title='EEG 연구 재출발 실험 V5'
    lead='기본 REVE부터 사용자별 적응을 학습하는 EEG 전용 모델까지, 같은 입력과 보정 예산으로 실제 비교한 결과다.'
    if finished and not full.empty:
        g=full[(full.dataset=='beta')&(full.condition=='clean')]
        raw=g[g.method=='B0_raw_supervised'].accuracy.mean()*100
        ref=g.drop_duplicates('seed').fbcca_accuracy.mean()*100
        lead=f'18개 비교를 완료했다. BETA에서 소형 EEG 모델은 {raw:.2f}%, FBCCA는 {ref:.2f}%였다. 사용자별 적응 학습의 추가 이점은 확인되지 않았다. 별도의 실제 전극 조건 실험을 이어간다.'
        if read(root.parent/'wearable_conditions_v1/finished.json').get('complete'):
            lead=lead.replace('별도의 실제 전극 조건 실험을 이어간다.','별도의 실제 전극 조건 비교 9개도 완료했다.')
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    body=f'''<header><div class="eyebrow">ACTUAL EXPERIMENTS / 2026-12-08</div><h1>{title}</h1>
<p class="meta">califreeEEG · {escape(branch)} · {timestamp}</p><p class="lead">{lead}</p></header>
<div class="grid stats"><div class="card stat"><strong>{count}/18 학습과 시험 완료</strong><p>6개 방법과 3개 사용자 분할 및 초기값. 특징 추출과 비학습 기준은 이 숫자에 넣지 않는다.</p></div>
<div class="card stat"><strong>{'전체 비교 완료' if finished else '부분 결과 / 실행 중'}</strong><p>GPU 5 한 개를 공유하며 PyTorch 메모리 상한은 12GiB다. 첫 raw 모델 두 조건은 CPU에서 학습과 시험을 수행했다.</p></div></div>
<div class="callout warn"><div class="callout-title">현재 판정 범위</div><p>일부 실행만 끝났으면 세 반복의 결론으로 쓰지 않는다. 새 foundation model 개발이나 실제 전극 접촉 보정 감소를 입증한 실험은 아니다. 공개 데이터에서 개인별 정답 기록 수와 합성 잡음의 영향을 비교한다.</p></div>
<h2 id="changes">이번에 실제로 바꾼 것</h2>
<p>기존 주파수 점수에 학습 점수를 더하던 경로를 이번 모델에서는 사용하지 않는다. REVE를 고정한 분류기에 어댑터, 잡음 학습, 예측 일관성을 순서대로 추가한다. 큰 변경은 REVE를 제외하고 EEG 파형을 직접 받는 소형 모델을 학습하는 것이다.</p>
<p>두 raw 모델은 같은 구조, 초기값, 사용자, 기록, 잡음, 학습 업데이트를 사용한다. 적응 학습 조건만 사용자별 준비 기록 5, 10, 20, 40개를 이용해 후보 중심을 수정한 뒤 별도 기록을 예측하는 손실을 추가한다. 이것은 새 사용자 적응을 위한 시도이며 원 ProtoNet의 새 클래스 평가를 재현한 것은 아니다.</p>
<p>양쪽 모두 같은 뒤통수 8채널, 200Hz, 2초 EEG를 사용한다. REVE도 원래 62채널 문맥의 캐시를 쓰지 않고 같은 8채널 입력에서 특징을 새로 추출했다. REVE 본체는 고정이며 raw 모델은 과제 전용 소형 모델을 처음부터 학습한다.</p>
<h2 id="runs">방법별 실제 상태와 W&B</h2>{table(['방법','시험까지 완료','소스 학습 완료','W&B'],status)}
<p class="caption">GPU 작업 상태: {escape(str(execution.get('state','준비 중')))}. 소스 학습 완료와 최종 시험 완료를 구분한다. 이 페이지는 완료 파일이 늘어날 때 자동 갱신되며 새로고침하면 반영된다.</p>
'''
    if not full.empty:
        plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                             'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'svg.fonttype':'none'})
        fig,axes=plt.subplots(1,2,figsize=(10,4.1),sharey=True)
        for ax,dataset in zip(axes,['wang','beta']):
            group=full[(full.dataset==dataset)&(full.condition=='clean')]
            for i,method in enumerate(LABELS):
                rows=group[group.method==method]
                if not len(rows):continue
                value=rows.accuracy.mean()*100;error=rows.accuracy.std()*100 if len(rows)>1 else 0
                ax.bar(i,value,color=COLORS[i],yerr=error,capsize=2)
                ax.text(i,value+3,f'{value:.1f}',ha='center',fontsize=8)
            base=group.drop_duplicates('seed').fbcca_accuracy.mean()*100
            ax.axhline(base,color='#68727e',ls='--',label=f'FBCCA {base:.1f}%')
            ax.set(xticks=np.arange(6),xticklabels=['R0','R1','R2','R3','B0','B1'],ylim=(0,105),title=dataset.upper(),ylabel='Accuracy (%)')
            ax.legend(fontsize=8,frameon=False,loc='upper left')
        body+='<h2 id="clean">개인 보정 없는 원본 EEG 시험</h2>'
        body+=figure(fig,'v5-clean',output,'원본 전체 시험 정확도. R0부터 R3는 REVE 대조군, B0와 B1은 raw 모델이다. 완료된 반복만 평균하며 오차막대는 반복 간 표준편차다. 막대가 없으면 미완료다. 각 데이터에서 같은 사용자 분할을 평가한 방법끼리 비교한다.')
        rows=[]
        for method,label in LABELS.items():
            row=[label]
            for dataset in ['wang','beta']:
                g=full[(full.method==method)&(full.dataset==dataset)&(full.condition=='clean')]
                row.append(f'{g.accuracy.mean()*100:.2f}% (n={len(g)})' if len(g) else '미완료')
            rows.append(row)
        body+=table(['방법','Wang','BETA'],rows,'동일 분할의 같은 시험 기록에서 비교한다. 이전 보고서의 다른 사용자 및 입력 조건 수치와 직접 상승률을 계산하지 않는다.')
        pairs=[]
        for before,after,label in [('R0_reve_linear','R1_reve_adapter','어댑터 추가'),
                                  ('R1_reve_adapter','R2_reve_noise','잡음 학습 추가'),
                                  ('R2_reve_noise','R3_reve_noise_consistency','일관성 추가'),
                                  ('B0_raw_supervised','B1_raw_episodic','사용자별 적응 학습 추가')]:
            a=full[full.method==before];b=full[full.method==after]
            p=a.merge(b,on=['seed','dataset','condition'],suffixes=('_before','_after'))
            for dataset in ['wang','beta']:
                q=p[(p.dataset==dataset)&(p.condition=='clean')]
                if len(q):pairs.append([label,dataset.upper(),f'{((q.accuracy_after-q.accuracy_before).mean()*100):+.2f}%p',len(q)])
        body+=table(['개별 변경','데이터','같은 반복의 평균 변화','비교 쌍 수'],pairs)
    if not curves.empty:
        body+='<h2 id="calibration">개인별 보정 자료량과 성능</h2><p>숫자는 클래스당 개수가 아닌 사용자당 총 정답 기록 수다. 80개를 미리 예약하고 모든 예산에서 같은 나머지 시험 기록을 사용한다. 보정용 입력은 원본이며, 시험에는 원본과 잡음 조건을 사용한다.</p>'
        fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
        for ax,dataset in zip(axes,['wang','beta']):
            for i,method in enumerate(LABELS):
                g=curves[(curves.method==method)&(curves.dataset==dataset)&(curves.condition=='clean')]
                if g.empty:continue
                means=g.groupby('budget').accuracy.mean()*100
                ax.plot(means.index,means.values,'o-',label=['R0','R1','R2','R3','B0','B1'][i],color=COLORS[i],lw=1.5,ms=3)
            reference=[]
            for path in root.glob('F1_reference_s*/test.csv'):
                frame=pd.read_csv(path);frame=frame[(frame.dataset==dataset)&(frame.condition=='clean')]
                if len(frame):reference.append(frame.groupby('budget').accuracy.mean())
            if reference:
                reference=pd.concat(reference,axis=1).mean(1)*100
                ax.plot(reference.index,reference.values,'s--',label='FBCCA/template',color='#68727e',ms=3)
            ax.set(xticks=[0,5,10,20,40,80],ylim=(0,100),xlabel='Total labeled trials per user',ylabel='Accuracy (%)',title=dataset.upper())
            ax.legend(fontsize=8,frameon=False,ncols=2,loc='lower right')
        body+=figure(fig,'v5-calibration',output,'같은 시험 기록에서의 개인별 보정 곡선. 설정은 검증 사용자에서만 선택했다. FBCCA 개인 템플릿은 모든 후보의 자료가 필요한 40개와 80개에서 비교하며, 그보다 작은 예산에서는 무보정 FBCCA를 유지한다. 전체 시험 표와는 보정 자료를 제외한 분모가 다르다.')
        rows=[]
        for method,label in LABELS.items():
            g=curves[(curves.method==method)&(curves.dataset=='beta')&(curves.condition=='clean')]
            row=[label]
            for budget in [0,5,10,20,40,80]:
                q=g[g.budget==budget];row.append(f'{q.accuracy.mean()*100:.2f}%' if len(q) else '미완료')
            rows.append(row)
        body+=table(['BETA / 동일 query','0개','5개','10개','20개','40개','80개'],rows)
        body+='<p class="caption">보정 전략은 무변경, 소형 모델의 gradient 업데이트, 개인 prototype 보정 중 검증에서 선택한다. 제시한 예산을 전부 사용하지 않고 무변경이 선택될 수도 있다. 균형 잡힌 자극 순서를 가정한 실험이며 자연스럽게 모인 임의의 기록에 대한 결과는 아니다.</p>'
    if not full.empty:
        body+='<h2 id="noise">학습하지 않은 잡음 조건</h2>'
        rows=[]
        for method,label in LABELS.items():
            g=full[(full.method==method)&(full.dataset=='beta')]
            row=[label]
            for view in ['clean','gaussian','channel','pink5']:
                q=g[g.condition==view];row.append(f'{q.accuracy.mean()*100:.2f}%' if len(q) else '미완료')
            rows.append(row)
        body+=table(['BETA 전체 시험','원본','Gaussian 10dB','한 채널 강한 잡음','미학습 pink 5dB'],rows)
        body+='<p>Pink 잡음은 최적화, 정규화 통계, 체크포인트 및 보정 설정 선택에 사용하지 않았다. 학습 잡음과 종류 및 강도가 함께 달라, 이 비교를 잡음 종류만의 효과로 해석하지 않는다.</p>'
    body+=wearable_section(root.parent/'wearable_conditions_v1',output)
    body+='''<h2 id="limits">해석 범위와 다음 판단</h2>
<p>완료된 모든 결과를 포함한다. 한 seed의 최고값이나 학습 loss 감소를 성공으로 판단하지 않는다. 보정량 대비 정확도는 비교할 수 있지만, 요구 성능과 허용 차이를 사전 등록한 정식 비열등성 검증은 아니다.</p>
<p>Wang과 BETA는 이전 개발에 여러 번 사용한 공개 코호트다. 사용자 분리는 유지했지만 완전히 새로운 최종 확인 자료는 아니다. 같은 세션 안에서 기록을 나눈 시험이며 실제 재착용이나 다른 날의 변화는 측정하지 않았다. Gaussian 및 pink 합성 잡음은 실제 전극 접촉이나 움직임의 검증을 대신하지 않는다.</p>
<p>V5의 18개 비교에는 초기 조건 prompt 및 잠재변수 모듈을 넣지 않았다. 별도의 웨어러블 비교에서는 실제 전극 종류와 임피던스로 외부 어댑터를 조절하는 단순한 조건 gate를 시험한다. 초기 설계 전체를 구현하거나 성공을 보장하는 실험은 아니다.</p>
<p>Raw 모델은 <a href="https://arxiv.org/abs/1611.08024">EEGNet</a>의 소형 시간 및 공간 합성곱 아이디어를 참고했으며 GroupNorm을 사용한다. 사용자별 준비 기록을 활용하는 손실은 <a href="https://arxiv.org/abs/1703.05175">Prototypical Networks</a>의 거리 기반 분류를 응용했다. 논문 결과 재현이나 새로운 사전학습 foundation model로 제시하지 않는다.</p>
<p class="audit">근거 산출물: study.json, input_audit.json, fbcca_recomputation_audit.json, 방법별 history.csv와 complete.json, split_wang.csv와 split_beta.csv, personal_selection.json과 personal_assignments.csv. 집계 CSV는 summary.csv와 personal_summary.csv다. 대용량 자료와 인증 정보는 공개하지 않는다.</p>'''
    html=DEFAULT_TEMPLATE.read_text()
    html=re.sub(r'(?s)(<article>).*?(</article>)',lambda m:m[1]+body+m[2],html,count=1)
    for key,value in {'{{제목}}':title,'{{repo}}':'califreeEEG','{{branch}}':branch,
                      '{{YYYY-MM-DD HH:MM}}':timestamp,'{{이 그림이 답하는 질문과 결론 한두 문장.}}':lead}.items():
        html=html.replace(key,escape(value))
    html=html.replace('</head>',f'<style>{EXTRA_CSS}</style></head>',1)
    if '{{' in html:raise ValueError('Unfilled template')
    temporary=output.with_name(output.name+f'.{os.getpid()}.tmp');temporary.write_text(html);temporary.replace(output)
    print(json.dumps({'completed_fits':count,'full_complete':finished,'output':str(output)},ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true')
    args=p.parse_args();last=None;until=time.monotonic()+6.5*3600
    while True:
        fingerprint=[str(p)+str(p.stat().st_mtime_ns) for p in args.root.glob('*_s*/complete.json')]
        fingerprint += [str(p)+str(p.stat().st_mtime_ns) for p in args.root.glob('F1_reference_s*/test.csv')]
        fingerprint += [str(read(args.root/'finished.json')),str(read(args.root/'execution_shared/status.json'))]
        wearable=args.root.parent/'wearable_conditions_v1'
        fingerprint += [str(p)+str(p.stat().st_mtime_ns) for p in wearable.glob('*_s*/complete.json')]
        fingerprint += [str(p)+str(p.stat().st_mtime_ns) for p in wearable.glob('*_s*/wandb.json')]
        fingerprint += [str(read(wearable/'finished.json')),str(read(wearable/'execution_corrected/status.json')),str(read(wearable/'progress.json'))]
        if fingerprint!=last:build(args.root,args.output);last=fingerprint
        all_finished=(read(args.root/'finished.json').get('complete') and read(wearable/'finished.json').get('complete')
                      and read(wearable/'execution_corrected/status.json').get('state')=='completed')
        if not args.watch or all_finished or time.monotonic()>until:return
        time.sleep(15)


if __name__=='__main__':main()
