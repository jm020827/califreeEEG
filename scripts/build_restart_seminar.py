#!/usr/bin/env python3
"""Build the compact V5 seminar report and clearly separate the unexecuted V6 plan."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from build_research_history import table, figure, EXTRA_CSS

REPO=Path(__file__).resolve().parents[1]
ROOT=Path('/mnt/ssd3/jm020827/califreeEEG/experiments/20261208')
TEMPLATE=Path('/home/jm020827/.codex/plugins/cache/SNUPI/r3-skills/1.17.4+codex.20261129114209/skills/html-viz/assets/template.html')
PLAN=REPO/'configs/experiments/calibration_filter_v6_plan_20261208.json'
MEETING=REPO/'docs/kr/restart_v5_followup_meeting_20261209.txt'
METHODS={
    'R0_reve_linear':'REVE 선형 분류기',
    'R1_reve_adapter':'어댑터 추가',
    'R2_reve_noise':'잡음 학습 추가',
    'R3_reve_noise_consistency':'예측 일관성 추가',
    'B0_raw_supervised':'REVE 없는 소형 EEG 모델',
    'B1_raw_episodic':'소형 모델에 개인 적응 학습 추가',
}


def load(path):
    return json.loads(path.read_text())


def build(output):
    v5=ROOT/'restart_v5';wearable=ROOT/'wearable_conditions_v1'
    assert load(v5/'finished.json')['fits']==18
    assert load(wearable/'finished.json')['fits']==9
    assert load(v5/'execution_shared/status.json')['state']=='completed'
    assert load(wearable/'execution_corrected/status.json')['state']=='completed'
    plan=load(PLAN)
    assert plan['status']=='designed_not_executed'
    source_paths=[v5/'summary.csv',v5/'personal_summary.csv',wearable/'summary.csv',
                  wearable/'personal_summary.csv',PLAN,MEETING]
    full=pd.read_csv(v5/'summary.csv');wet=pd.read_csv(wearable/'summary.csv')
    personal=pd.read_csv(wearable/'personal_summary.csv')
    clean=full[(full.dataset=='beta')&(full.condition=='clean')]
    assert clean.groupby('method').size().eq(3).all()
    assert wet.groupby(['mode','electrode_type']).size().eq(3).all()
    beta=clean.groupby('method').accuracy.mean()*100
    meta=wet.groupby(['mode','electrode_type']).accuracy.mean()*100
    refs=wet.drop_duplicates(['seed','electrode_type']).groupby('electrode_type').fbcca_accuracy.mean()*100
    beta_ref=clean.drop_duplicates('seed').fbcca_accuracy.mean()*100
    dry=personal[(personal['mode']=='type_impedance')&(personal.profile=='self_dry')].groupby('budget').accuracy.mean()*100
    pink=full[(full.dataset=='beta')&(full.condition=='pink5')].groupby('method').accuracy.mean()*100
    noise_gain=pink['R2_reve_noise']-pink['R1_reve_adapter']
    condition_gain=meta['type_impedance','dry']-meta['no_condition','dry']

    title='개인 보정 감소 실험 보고와 다음 검증 계획'
    seminar_title='모델 의존성 및 실제 전극 조건에 따른 개인 보정 효과 검증'
    research=(
        '기존 결합 모델의 성능이 주파수 해독기에 크게 의존한 결과를 바탕으로, REVE 활용과 개인 적응 학습의 효과를 분리하여 검증하였다. '
        'Wang과 BETA를 혼합 학습하고 새로운 피험자를 평가하면서, 고정 REVE 분류기에 어댑터, 잡음 학습, 잡음 유무에 따른 예측 일관성을 순차 추가하였다. '
        '또한 REVE 없이 EEG를 직접 처리하는 소형 모델과 소량의 개인 기록으로 적응하는 과정까지 학습한 모델을 비교하였다. '
        f'세 차례 반복한 BETA 시험에서 REVE 선형 분류기는 {beta["R0_reve_linear"]:.2f}%, 잡음 및 일관성 모델은 {beta["R3_reve_noise_consistency"]:.2f}%, '
        f'소형 모델은 {beta["B0_raw_supervised"]:.2f}%, 개인 적응 학습 추가 시 {beta["B1_raw_episodic"]:.2f}%였으며, 비학습 해독기 FBCCA의 {beta_ref:.2f}%에 미치지 못하였다. '
        '이어 102명의 건식 및 습식 전극 기록을 이용하여, 같은 REVE 어댑터에 전극 종류와 접촉 상태 관련 측정값인 임피던스를 제공하는 실험을 수행하였다. '
        f'건식 정확도는 조건 정보 없이 {meta["no_condition","dry"]:.2f}%, 두 정보를 제공할 때 {meta["type_impedance","dry"]:.2f}%로 소폭 상승했으나 FBCCA의 {refs["dry"]:.2f}%보다 낮았다. '
        f'동일한 건식 시험 기록에서 개인 정답 24개를 제공한 효과도 {dry[0]:.2f}%에서 {dry[24]:.2f}%로 제한적이었다. 총 27개 학습과 평가를 완료하였다.'
    )
    reflection=(
        '이번 실험은 모델과 조건 정보의 기여를 분리하고 합성 잡음 평가를 실제 전극 조건으로 확장했다는 점에서 진전이 있다. '
        '다만 개선 폭이 작고 기준 해독기를 넘지 못했으며, 이를 REVE의 한계나 실패 원인의 규명으로 단정할 수 없다. '
        '건식과 습식 기록은 동시에 측정한 깨끗한 신호와 잡음 신호의 쌍이 아니며, 임피던스 순서의 문서 불일치도 남아 있다. '
        '습식 기록 재사용은 실제 착용 순서까지 검증한 결과가 아니다. 공개 자료를 반복 사용한 탐색 결과라는 한계도 있다. '
        '다음에는 보정 효과가 분명한 기준을 확인한 뒤, 같은 시험 기록에서 개인 자료를 줄여도 성능을 유지하는지 검증할 필요가 있다.'
    )
    assert len(research)<=1000 and len(reflection)<=500
    assert all(c not in research+reflection for c in ['·','•','⋅'])
    text=f'제목\n{seminar_title}\n\n연구 / 세미나 내용\n{research}\n\n반성 및 평가\n{reflection}\n'
    (REPO/'docs/kr/restart_v5_seminar_20261208.txt').write_text(text)

    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    lead='27개 학습과 평가를 완료하였다. 모델 및 전극 조건 입력의 작은 개선은 있었으나 실용적인 개인 보정 감소는 입증하지 못하였다. 다음에는 강한 해독기 앞단의 신호 필터를 검증한다.'
    parts=[f'''<header><div class="eyebrow">EXPERIMENT REPORT / NEXT STUDY DESIGN</div>
<h1>{title}</h1><p class="meta">califreeEEG / {escape(branch)} / {stamp}</p><p class="lead">{lead}</p></header>
<div class="reading"><a href="#seminar">제출용 연구 내용</a><a href="#reflection">반성 및 평가</a><a href="#changes">이전과의 차이</a><a href="#results">실제 결과</a><a href="#next">다음 실험</a><a href="#meeting">회의록</a></div>
<div class="grid summary-cards"><div class="card stat"><strong>27개 완료</strong><p>모델 비교 18개와 실제 전극 조건 비교 9개. 각 조건은 세 차례 반복하였다.</p></div>
<div class="card stat"><strong>보정 감소 미입증</strong><p>분류 정확도는 비학습 기준 FBCCA에 미치지 못하였다.</p></div>
<div class="card stat"><strong>다음 실험은 설계 단계</strong><p>신호 필터와 전극 간 전이를 검증하는 계획이다. 새 학습은 시작하지 않았다.</p></div></div>
<h2 id="seminar">연구 / 세미나 내용</h2><p class="caption">제목: {seminar_title} / 공백 포함 {len(research)}자, 1,000자 이내</p>
<div class="card prose"><p>{research}</p></div>
<h2 id="reflection">반성 및 평가</h2><p class="caption">공백 포함 {len(reflection)}자, 500자 이내</p><div class="card prose"><p>{reflection}</p></div>
<h2 id="changes">이전과 구조적으로 달라진 부분</h2>
<p>이번 변화는 프로젝트 안에서 가설과 비교 방법을 바꾼 것이다. 아래 방법 자체가 최초로 제안된 알고리즘이라는 뜻은 아니다.</p>
<div class="grid change-cards"><div class="card"><span class="tag">변화 1</span><h3>REVE가 꼭 필요한가</h3><p><strong>이전</strong> 주파수 점수와 REVE 점수를 결합하였다.</p><p><strong>이번</strong> 결합을 제거한 REVE 분류기와 REVE 없는 소형 EEG 모델을 같은 입력으로 비교하였다.</p><p class="caption">REVE 없는 모델이 더 높았으나, 두 모델 모두 FBCCA보다 낮았다.</p></div>
<div class="card"><span class="tag">변화 2</span><h3>적응 과정을 학습에 넣기</h3><p><strong>이전</strong> 기본 분류를 학습한 뒤 개인 자료로 보정하였다.</p><p><strong>이번</strong> 다른 학습 피험자의 소량 준비 기록을 보고 별도 기록을 맞히는 과정도 학습하였다.</p><p class="caption">같은 구조의 일반 학습보다 BETA 정확도가 {(beta['B1_raw_episodic']-beta['B0_raw_supervised']):+.2f}%p 변하였다.</p></div>
<div class="card"><span class="tag">변화 3</span><h3>실제 전극 차이를 평가하기</h3><p><strong>이전</strong> 주로 EEG에 계산으로 잡음을 추가하였다.</p><p><strong>이번</strong> 같은 참여자의 건식 및 습식 기록에서 전극 종류와 임피던스 입력을 비교하였다.</p><p class="caption">건식의 평균 개선은 {condition_gain:+.2f}%p였다. 자유로운 접촉 불량을 시험한 결과는 아니다.</p></div></div>
<h2 id="results">실제 시험 결과</h2><p>모든 숫자는 새로운 피험자 시험의 세 반복 평균이다. 검증 피험자에서만 체크포인트와 개인 보정 설정을 선택하였다. BETA는 혼합 학습에 포함되었으므로 Wang만 학습한 뒤 BETA 전체를 맞히는 과거 시험과 다르다.</p>''']

    font=Path('/home/jm020827/exoego/reports/site/assets/NotoSansKR.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':13,'axes.titlesize':14,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'svg.fonttype':'none'})
    left_fig,left_ax=plt.subplots(figsize=(5.8,4.9),layout='constrained')
    right_fig,right_ax=plt.subplots(figsize=(5.8,4.9),layout='constrained')
    axes=[left_ax,right_ax]
    labels=['REVE 선형','어댑터 추가','잡음 학습 추가','일관성 추가','소형 EEG 모델','개인 적응 추가','FBCCA']
    values=[beta[k] for k in METHODS]+[beta_ref]
    errors=[clean[clean.method==k].accuracy.std()*100 for k in METHODS]+[clean.drop_duplicates('seed').fbcca_accuracy.std()*100]
    axes[0].barh(np.arange(7),values,color=['#b8b0d0','#9b8cc0','#8474b1','#6a56a2','#4c8993','#34748d','#727d85'],xerr=errors,capsize=2)
    axes[0].set(yticks=np.arange(7),yticklabels=labels,xlim=(0,105),xlabel='정확도 (%)',title='BETA / 40개 후보')
    axes[0].invert_yaxis()
    for i,value in enumerate(values):axes[0].text(value+errors[i]+1.2,i,f'{value:.2f}',va='center',fontsize=11)
    modes=['no_condition','electrode_type','type_impedance']
    values=[meta[m,'dry'] for m in modes]+[refs['dry']]
    errors=[wet[(wet['mode']==m)&(wet.electrode_type=='dry')].accuracy.std()*100 for m in modes]+[wet[wet.electrode_type=='dry'].drop_duplicates('seed').fbcca_accuracy.std()*100]
    axes[1].barh(np.arange(4),values,color=['#b8b0d0','#8474b1','#4c8993','#727d85'],xerr=errors,capsize=2)
    axes[1].set(yticks=np.arange(4),yticklabels=['조건 정보 없음','전극 종류','임피던스 추가*','FBCCA'],xlim=(0,105),xlabel='정확도 (%)',title='실제 건식 전극 / 12개 후보')
    axes[1].invert_yaxis()
    for i,value in enumerate(values):axes[1].text(value+errors[i]+1.2,i,f'{value:.2f}',va='center',fontsize=11)
    parts.append('<div class="grid result-figures">'+
        figure(left_fig,'seminar-v5-beta',output,'BETA에서의 모델 비교. Wang과 BETA를 혼합 학습한 후 새로운 BETA 피험자를 시험한 결과다.')+
        figure(right_fig,'seminar-v5-dry',output,'별도 12후보 데이터의 실제 건식 전극 시험. *임피던스 결과는 순서 정렬 가정이 포함된 탐색 결과다.')+'</div>')
    parts.append('<p class="caption">그림 안에서 방법을 비교한다. 두 그림은 후보 수와 참여자가 달라 정확도를 서로 직접 비교하지 않는다. 오차막대는 사용자 분할과 초기값을 함께 바꾼 세 반복의 표준편차이며 신뢰구간이 아니다.</p>')
    rows=[[label,f'{beta[key]:.2f}%'] for key,label in METHODS.items()]
    rows.append(['FBCCA / 비학습 대조군',f'{beta_ref:.2f}%'])
    parts.append('<h3>모델과 학습 방식 비교</h3>'+table(['Wang과 BETA 혼합 학습 / 새로운 BETA 피험자','정확도'],rows))
    rows=[]
    for mode,label in [('no_condition','조건 정보 없음'),('electrode_type','전극 종류'),('type_impedance','전극 종류 + 임피던스*')]:
        rows.append([label,f'{meta[mode,"dry"]:.2f}%',f'{meta[mode,"wet"]:.2f}%'])
    rows.append(['FBCCA / 비학습 대조군',f'{refs["dry"]:.2f}%',f'{refs["wet"]:.2f}%'])
    parts.append('<h3>실제 전극 조건 비교</h3>'+table(['고정 REVE와 동일 어댑터 / 입력 조건만 변경','건식','습식'],rows))
    parts.append(f'''<div class="callout info"><div class="callout-title">작지만 확인된 변화와 남은 차이</div>
<p>학습에서 제외한 pink 잡음 조건에서 잡음 학습을 추가하면 BETA 정확도가 {pink['R1_reve_adapter']:.2f}%에서 {pink['R2_reve_noise']:.2f}%로 {noise_gain:+.2f}%p 변하였다. 합성 잡음의 종류와 강도가 함께 바뀐 시험이며 실제 접촉 잡음에 대한 효과로 확대하지 않는다.</p></div>
<p>임피던스 조건의 동일한 건식 시험 기록에서는 개인 정답 0개일 때 {dry[0]:.2f}%, 24개 제공 시 {dry[24]:.2f}%였다. 이는 보정용 기록을 제외한 결과여서 위 전체 시험 표와 분모가 다르다. 조건 정보 및 개인 보정의 효과가 작아 현재 설정에서 실용적인 보정 감소를 입증하지 못하였다.</p>
<details><summary>해석할 때 확인할 제한</summary><p>REVE는 고정한 상태이며 이번 결과는 현재 입력, 외부 분류기 및 학습 예산에 대한 결과다. REVE 자체의 성능 한계를 확정한 것이 아니다. 건식과 습식은 같은 순간의 원본 및 잡음 신호 쌍이 아니며 둘 모두 소스 학습에 포함되었다.</p>
<p>임피던스 축의 원본 평균은 논문의 건식 및 습식 평균과 맞지만 설명서 순서와 충돌한다. 저자가 정정한 순서는 아니므로 해당 비교는 탐색 결과다. 이번 습식→건식 시험은 실제 착용 순서를 확인하지 않은 오프라인 전극 간 전이 평가이며, 과거 습식 자료 재사용의 인과적 검증으로 부르지 않는다.</p>
<p>이미 개발에 사용한 공개 자료를 다시 평가한 탐색 연구다. 새로운 날의 측정, 설치 시간, 임의의 접촉 불량 및 움직임에 대한 효과는 측정하지 않았다. 초기 조건 prompt 및 잠재변수 설계 전체를 재현한 실험도 아니다.</p></details>
<h2 id="next">다음 실험 설계</h2><p><span class="tag warn">설계 완료 / 학습 미실행</span></p>
<p><strong>다음 질문은 “기준 성능을 유지하는 데 필요한 개인 정답 기록을 줄일 수 있는가”로 좁힌다.</strong> FBCCA는 여러 주파수 구간에서 EEG와 후보 기준파의 유사도를 비교하는 해독기다. 다음 학습에서는 이 규칙을 유지하고, 그 앞에서 신호를 조합하는 작은 필터를 바꾼다.</p>
<ol class="steps"><li><strong>먼저 보정의 이득이 있는 기준을 만든다</strong><p>개인 자료를 쓰지 않는 FBCCA와 개인 반복 신호를 이용하는 TRCA를 같은 후반 기록에서 비교한다. 보정 자료 48개가 검증 사용자에서 무보정 기준보다 3%p 이상 높아지는지 확인한다. 차이가 없으면 개인 자료 감소를 주장할 기준부터 다시 점검한다.</p></li>
<li><strong>분류기 대신 작은 신호 필터를 학습한다</strong><p>8채널 EEG를 2개 또는 4개의 조합 신호로 줄인 뒤 같은 해독기로 평가한다. 동일 전극끼리 준비 기록과 시험 기록을 연결하는 학습, 습식과 건식을 교차 연결하는 학습, 교차 연결에 약한 합성 잡음만 추가하는 학습을 비교한다.</p></li>
<li><strong>자료량을 줄여도 성능이 유지되는지 시험한다</strong><p>개인 정답 0, 12, 24, 48개에서 비교하고 모든 방법에 같은 후반 시험 기록을 사용한다. 24개로 48개 기준의 정확도보다 2%p 이내로 낮은 성능을 유지하는 것을 후보 목표로 둔다. 0개 FBCCA가 이미 그 목표를 만족하면 이를 우선하며, 학습 모델의 보정 감소 성과로 포장하지 않는다.</p></li></ol>''')
    parts.append(table(['다음 비교','이번과 달라지는 점','확인할 효과'],[
        ['FBCCA와 정식 TRCA 대조군','기존 개인 템플릿 CCA 결합을 TRCA로 부르지 않고 별도로 검증','개인 보정 자체가 얼마나 이득을 주는가'],
        ['같은 전극 준비 기록 → 같은 전극 시험','소형 신호 필터를 학습하고 주파수 해독 규칙 유지','필터 학습의 기본 효과'],
        ['습식 준비 기록 → 건식 시험 및 역방향','같은 구조와 기록을 쓰되 준비 및 시험 전극의 연결만 교체','배포 상황과 비슷한 적응 학습의 효과'],
        ['전극 교차 학습에 약한 합성 잡음 추가','추가 일관성 손실 없이 잡음 학습만 추가','잡음 학습의 추가 효과'],
        ['동일 차원의 비학습 PCA 필터','차원만 줄인 경우를 같은 차원으로 비교','단순 차원 축소와 학습 효과 분리']]))
    parts.append('''<div class="callout warn"><div class="callout-title">성공 기준이며 예상 성능이 아니다</div><p>48개 대비 24개와 허용 차이 2%p는 다음 실험 전에 정한 후보 판단 기준이다. 달성을 보장하지 않으며 평균만 좋다고 비열등성을 확정하지 않는다. 피험자별 차이와 다섯 반복의 변동도 함께 보고한다.</p></div>
<details><summary>누수 방지와 실행 조건</summary>
<p>같은 참여자의 두 전극 기록을 학습 62명, 검증 20명, 시험 20명 중 같은 쪽에 둔다. 초기 4개 블록을 보정용으로 예약하고 뒤 6개 블록의 72개 기록을 모든 예산에서 고정한다. 이 시험 기록은 이번의 3~10블록과 달라 모든 대조군을 다시 계산한다.</p>
<p>정답 기록 수는 클래스당 수가 아닌 사용자당 총수다. 추가적인 무정답 기록 수집은 기본안에 넣지 않는다. 습식 정답을 쓰고 건식 정답을 쓰지 않았더라도 총 개인 자료가 0개인 것은 아니다. 실제 과거 습식 기록 재사용은 공식 착용 순서가 확인된 습식 선착용 참여자에서 별도로 평가한다.</p>
<p>TRCA는 같은 후보의 반복 기록이 필요하므로 12개 예산의 후보당 1개에서는 별도 TRCA 학습을 표기하지 않는다. 해당 예산에는 템플릿 CCA를 구분해 표시한다. 임피던스는 정렬이 독립적으로 확인될 때까지 후속 주요 비교에서 제외한다.</p>
<p>채널별 상수 배율이나 되돌릴 수 있는 8×8 변환은 일반적인 CCA의 최대 상관값을 바꾸지 않는다. 따라서 8채널을 2개 또는 4개로 축소하는 필터를 설계하고, 같은 차원의 비학습 필터를 대조군에 넣는다.</p>
<p>필터 차원, 잡음 강도와 체크포인트는 검증 피험자에서만 선택한다. 시험 정답이나 전체 시험 신호로 파라미터를 조정하지 않는다. 같은 분할에서 모든 대조군을 맞춰 비교하고, 반복 분할에 다시 등장한 피험자를 독립적인 새 참여자로 세지 않는다.</p>
<p>기준 해독기 검증을 먼저 수행하며 통과 시 학습 조건 3개와 차원 2개를 5회 반복한다. 최대 30개 학습이며 GPU 한 개와 종료 시각이 있는 tmux 작업으로 진행하는 계획이다. 이번 요청에서는 GPU를 점유하거나 W&B 학습 실행을 새로 만들지 않았다.</p></details>
<h2 id="evidence">결과와 계획의 근거</h2>
<p><a href="20261208-2017-restart-v5.html">27개 실행의 전체 결과와 보정 곡선</a> / <a href="20261125-1324-research-history.html">이전 연구 경과</a></p>
<p class="caption">W&B 링크는 프로젝트 접근 권한이 필요할 수 있다. 이 페이지의 요약과 그림은 별도 로그인 없이 읽을 수 있다. 원본 EEG, 개인 정보와 인증 값은 공개하지 않는다.</p>''')
    links=[]
    for root,mapping in [(v5,METHODS),(wearable,{'no_condition':'조건 없음','electrode_type':'전극 종류','type_impedance':'전극 종류와 임피던스'})]:
        for method,label in mapping.items():
            runs=[load(root/f'{method}_s{seed}/wandb.json') for seed in [42,123,456]]
            links.append([label,' / '.join(f'<a href="{escape(link["url"])}">반복 {seed}</a>' for seed,link in zip([42,123,456],runs))])
    parts.append('<details><summary>실제 W&B 실행 27개</summary>'+table(['방법','완료된 실행'],links)+'</details>')
    parts.append('''<p class="caption">기준 방법의 근거: <a href="https://pubmed.ncbi.nlm.nih.gov/28436836/">TRCA 원 논문</a>, <a href="https://github.com/mnakanishi/TRCA-SSVEP">저자 기준 코드</a>, <a href="https://www.mdpi.com/1424-8220/21/4/1256">실제 전극 데이터와 전극 전이 해독 방법</a>. 순서 확인은 원 논문 2.4절, 전극 전이는 3.6절을 따른다. 가역 변환의 CCA 불변성은 <a href="https://www.cse.iitk.ac.in/users/piyush/courses/pml_winter16/FnT_dimensionReduction.pdf">Canonical Correlation Analysis 3.6.2절</a>을 참고하였다. 논문 정확도 수치를 이번 결과로 옮겨 쓰지 않았다.</p>''')
    meeting_text=' '.join(MEETING.read_text().split())
    meeting_html='<h2 id="meeting">회의록 초안</h2><div class="card prose"><p>'+escape(meeting_text)+'</p></div>'
    body=''.join(parts).replace('<h2 id="evidence">',meeting_html+'<h2 id="evidence">',1)
    assert '·' not in body and '•' not in body and '⋅' not in body
    html=TEMPLATE.read_text()
    html=re.sub(r'(?s)(<article>).*?(</article>)',lambda m:m[1]+body+m[2],html,count=1)
    for key,value in {'{{제목}}':title,'{{repo}}':'califreeEEG','{{branch}}':branch,
                      '{{YYYY-MM-DD HH:MM}}':stamp,'{{이 그림이 답하는 질문과 결론 한두 문장.}}':lead}.items():
        html=html.replace(key,escape(value))
    extra=EXTRA_CSS+'''
      .summary-cards{grid-template-columns:repeat(3,minmax(0,1fr));margin-top:24px}
      .summary-cards strong{font-size:19px}.change-cards{grid-template-columns:repeat(3,minmax(0,1fr))}
      .change-cards h3{font-size:17px;margin:12px 0}.change-cards p{font-size:14px}
      .result-figures{grid-template-columns:repeat(2,minmax(0,1fr))}.result-figures figure{margin:0}
      .prose p{font-size:15px;line-height:1.95;margin:0}.table-wrap table{min-width:490px}
      @media(max-width:1100px){.change-cards{grid-template-columns:1fr}.change-cards p{font-size:15px}}
      @media(max-width:650px){.summary-cards,.result-figures{grid-template-columns:1fr}.table-wrap table{min-width:430px}}
    '''
    html=html.replace('</head>',f'<style>{extra}</style></head>',1)
    assert '{{' not in html
    output.write_text(html)
    provenance={'generated_kst':stamp,'report_characters':{'research':len(research),'reflection':len(reflection)},
        'completed_fits':27,'next_experiment_status':plan['status'],
        'source_sha256':{str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p.relative_to(ROOT)):
                         hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    output.with_suffix('.provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'html':str(output),'research_characters':len(research),'reflection_characters':len(reflection),
                      'text':'docs/kr/restart_v5_seminar_20261208.txt','next_plan_status':plan['status']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.output)
