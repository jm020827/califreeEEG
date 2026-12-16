#!/usr/bin/env python3
"""Build an evidence-linked, standalone colleague handoff from completed studies.

No model/GPU/network work. Uses experiment CSVs rather than copying best scores
from prose. The html-viz template chrome is copied without changing its scripts
or stylesheet. Invoke viz_path.sh before and after this generator.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
from html import escape
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OLD = Path('/mnt/ssd3/jm020827/califreeEEG/experiments')
NEW = Path('/home/jm020827/califreeEEG-data/experiments')
V4 = NEW / '20261027/calibration_transfer_v4'
V3 = NEW / '20261021/transfer_v3/pilot'
V2 = OLD / '20261013/multidataset_calibration_v2'
W = 'https://wandb.ai/jm020827/calibration-free-eeg'
DATASETS = {'wang': 'Wang', 'beta': 'BETA', 'dong2023': 'Dong',
            'lee2019_ssvep': 'Lee', 'nakanishi2015': 'Nakanishi',
            'kalunga2016': 'Kalunga', 'physionet_mi': 'PhysioNet MI',
            'bnci2014_001': 'BNCI MI', 'mental_arithmetic': 'Mental arithmetic'}
ORDER = ['wang', 'beta', 'dong2023', 'nakanishi2015', 'lee2019_ssvep', 'kalunga2016']
METHODS = {
    'quality_aug': '주파수 요약 기반 채널 비중', 'reve_aug': 'REVE 비중 + 잡음 학습',
    'reve_consistency': 'REVE 비중 + 잡음·일관성',
    'legacy_gate': '기존의 작은 채널 비중 보정',
    'spectral_candidate': '후보별 보정 · REVE 없음',
    'reve_reduced': '후보별 보정 · REVE 축소 특징',
    'reve_candidate': '후보별 보정 · REVE + 잡음·일관성',
    'reve_clean': '후보별 보정 · REVE, 원본만 학습',
    'reve_aug_only': '후보별 보정 · REVE + 잡음, 일관성 없음',
    'reve_groupdro': '후보별 보정 · 데이터별 손실 가중',
    'linear_clean': 'REVE + 선형 분류기', 'adapter_clean': 'REVE + 잔차 어댑터',
    'adapter_noise': 'REVE + 잔차 어댑터 + 잡음·일관성',
}
SOURCES: dict[str, dict] = {}


def read_csv(path: Path, label: str) -> pd.DataFrame:
    raw = path.read_bytes()
    SOURCES[label] = {'file': path.name, 'rows': len(pd.read_csv(path)),
                      'sha256': hashlib.sha256(raw).hexdigest()}
    return pd.read_csv(path)


def table(headers, rows, caption=''):
    head = ''.join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return (f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>'
            + (f'<p class="caption">{caption}</p>' if caption else ''))


def pct(value):
    return '미측정' if pd.isna(value) else f'{100 * float(value):.2f}%'


def delta(value):
    return f'<span class="{"pos" if value >= 0 else "neg"}">{value * 100:+.2f}%p</span>'


def ref(number):
    return f'<a class="ref" href="#source-{number}">[근거 {number}]</a>'


def callout(title, text, kind='info'):
    return f'<div class="callout {kind}"><div class="callout-title">{title}</div><p>{text}</p></div>'


def figure(fig, name, output, caption):
    folder = output.parent / 'research-history-figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f'{name}.svg', bbox_inches='tight')
    path = folder / f'{name}.png'
    fig.savefig(path, dpi=165, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    data = base64.b64encode(path.read_bytes()).decode()
    return (f'<figure class="card chart"><img alt="{escape(caption)}" '
            f'src="data:image/png;base64,{data}" loading="lazy" width="1100">'
            f'<figcaption>{caption}</figcaption></figure>')


def prepare_figures(ss, personal, tasks, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold',
                         'axes.grid': True, 'grid.alpha': .16, 'axes.axisbelow': True,
                         'svg.fonttype': 'none'})
    charts = {}
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    labels = ['A4', 'Harmonic', 'A4 + harmonic', 'No channel\ncorruption', 'Gated (3 seeds)']
    values = [2.830357142857143, 47.785714285714285, 27.27678571428571, 34.875, 47.31]
    ax.barh(np.arange(5), values, color=['#bb4b58', '#76818e', '#9784d3', '#8472c2', '#3e829d'])
    for i, value in enumerate(values): ax.text(value + .8, i, f'{value:.2f}%', va='center')
    ax.axvline(2.5, ls=':', color='#bb4b58', lw=1)
    ax.set(yticks=np.arange(5), yticklabels=labels, xlim=(0, 60), xlabel='BETA accuracy (%)')
    ax.invert_yaxis()
    charts['early'] = figure(fig, '01-early-transfer', output,
        '그림 1 · Wang 학습 → BETA 70명 전체 시험. 초기 네 값은 seed 42, gated는 3회 평균이다. '
        '같은 시험 코호트이지만 구조·손실·학습 예산이 모두 같지는 않으므로 단일 요소의 효과로 해석하지 않는다. '
        'Harmonic은 학습하지 않은 별도 해독기다. [근거 2–5]')

    clean = ss[(ss.arm == 'lee_all') & (ss.condition == 'clean')]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(6)
    for j, (method, label, color) in enumerate([
        ('fbcca', 'FBCCA', '#8b929c'), ('spectral_candidate', 'Candidate: no REVE', '#579294'),
        ('reve_candidate', 'Candidate: REVE + noise', '#7762b3')]):
        rows = [clean[(clean.dataset == d) & (clean.method == 'reve_candidate')].iloc[0]
                if method == 'fbcca' else clean[(clean.dataset == d) & (clean.method == method)].iloc[0]
                for d in ORDER]
        y = [r.fbcca_accuracy * 100 if method == 'fbcca' else r.accuracy * 100 for r in rows]
        err = None if method == 'fbcca' else [r.accuracy_std * 100 for r in rows]
        ax.bar(x + (j-1)*.25, y, .24, label=label, color=color, yerr=err, capsize=2)
    ax.set(xticks=x, xticklabels=[DATASETS[d] for d in ORDER], ylim=(0, 110), ylabel='Accuracy (%)')
    ax.legend(loc='upper center', ncols=3, fontsize=8, frameon=False)
    charts['latest'] = figure(fig, '02-v4-readout', output,
        '그림 2 · 최신 v4의 개인 보정 없는 원본 EEG 시험. REVE 없는 후보별 보정과도 비교했다. '
        '오차막대는 SSVEP 사용자 분할·초기값 3회의 표준편차다. 데이터마다 후보 수와 시험 사용자가 달라 '
        '서로 다른 데이터의 막대 높이로 난이도나 우열을 비교하면 안 된다. Kalunga는 소스 학습에서 제외했다. [근거 11]')

    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    p = personal[(personal.arm == 'lee_all') & (personal.method == 'reve_candidate') &
                 (personal.dataset == 'beta') & (personal.condition == 'clean')]
    our = pd.concat([p[(p.strategy == 'model') & (p.k == 0)], p[p.strategy == 'model_gradient']]).sort_values('k')
    base = pd.concat([p[(p.strategy == 'fbcca') & (p.k == 0)], p[p.strategy == 'fbcca_template']]).sort_values('k')
    assert list(our.k) == [0, 1, 2] and list(base.k) == [0, 1, 2]
    ax.errorbar(our.support_trials, our.accuracy * 100, yerr=our.accuracy_std*100,
                fmt='o-', capsize=4, label='REVE candidate + personal gradient', color='#7762b3')
    ax.plot(base.support_trials, base.accuracy*100, 's--', label='FBCCA + personal template', color='#687481')
    ax.set(xticks=[0,40,80], xlim=(-5,85), ylim=(0,100),
           xlabel='Labeled support trials per user (40 candidate classes)', ylabel='Accuracy (%)')
    ax.legend(loc='lower right', fontsize=9)
    charts['calibration'] = figure(fig, '03-beta-label-budget', output,
        '그림 3 · BETA에서 같은 시험 기록을 유지한 개인별 보정 곡선. 클래스당 1·2개는 사용자당 40·80개의 정답 기록이다. '
        '이 그림은 일부 사용자 보정 효과를 보여주지만 접촉 불량 해결이나 설치 시간 단축을 측정하지 않는다. '
        '전체 시험 표와는 보정용 자료를 뺀 분모가 다르다. [근거 11]')

    paired = ss[(ss.method == 'reve_candidate') & (ss.condition == 'clean')].pivot(
        index='dataset', columns='arm', values='accuracy')
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    changes = [(paired.loc[d, 'lee_all']-paired.loc[d, 'lee6'])*100 for d in ORDER]
    ax.barh(np.arange(6), changes, color=['#3e829d' if v>=0 else '#bb4b58' for v in changes])
    for i, v in enumerate(changes): ax.text(v + (.06 if v>=0 else -.06), i, f'{v:+.2f}',
                                           ha='left' if v>=0 else 'right', va='center')
    ax.set(yticks=np.arange(6), yticklabels=[DATASETS[d] for d in ORDER],
           xlabel='Accuracy change (percentage points)', xlim=(-1.2, 4.3))
    ax.axvline(0, color='#687481', lw=1); ax.invert_yaxis()
    charts['expansion'] = figure(fig, '04-lee-paired-expansion', output,
        '그림 4 · Lee 소스 학습 사용자를 6명에서 34명으로 늘린 짝지은 비교. 원본·REVE+잡음 조건이며 '
        '두 학습군은 같은 시험 사용자를 평가했다. Lee 자체는 +1.20%p이나 다른 데이터에 일관된 상승은 없다. '
        '54명 전원을 학습시킨 것이 아니라 나머지 사용자는 검증·시험에 남겼다. [근거 11]')

    fig, ax = plt.subplots(figsize=(8.6, 3.6)); x=np.arange(3)
    datasets=['physionet_mi','bnci2014_001','mental_arithmetic']
    for j,(m,label,color) in enumerate([('linear_clean','Linear head','#8b929c'),
                                      ('adapter_clean','Adapter','#579294'),
                                      ('adapter_noise','Adapter + noise','#7762b3')]):
        rows=[tasks[(tasks.method==m)&(tasks.dataset==d)&(tasks.condition=='clean')].iloc[0] for d in datasets]
        ax.bar(x+(j-1)*.24,[r.balanced_accuracy*100 for r in rows],.23,
               yerr=[r.balanced_accuracy_std*100 for r in rows],capsize=3,label=label,color=color)
    ax.set(xticks=x, xticklabels=['PhysioNet MI\n4 classes','BNCI MI\n4 classes','Mental arithmetic\n2 classes'],
           ylim=(0,100),ylabel='Balanced accuracy (%)')
    ax.legend(frameon=False,ncols=3,fontsize=8,loc='upper center')
    charts['tasks']=figure(fig,'05-separate-tasks',output,
        '그림 5 · SSVEP와 정답을 섞지 않은 별도 과제 시험. 클래스별 성능을 같은 비중으로 계산한 balanced accuracy다. '
        '사용자 분할은 고정이며 오차막대는 초기값 3회의 표준편차다. 어댑터·잡음 학습은 이 설정에서 '
        '원본 선형 분류기를 넘지 못했다. 논문과 전처리·분할·학습 범위가 달라 논문 점수의 직접 재현 비교는 아니다. [근거 12]')
    return charts


ARCHITECTURE = '''
<figure class="card"><svg viewBox="0 0 860 470" role="img" aria-label="초기 모델과 현재 모델의 차이">
<defs><marker id="arrow-history" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="arrowhead" d="M0 0 L10 5 L0 10z"/></marker></defs>
<text class="label-strong" x="20" y="28">초기 계획 · 수집 조건을 명시해 적응</text>
<rect class="node-info" x="20" y="52" width="170" height="66"/>
<text class="label" x="105" y="80" text-anchor="middle">EEG + 전극 위치</text><text class="label-muted" x="105" y="103" text-anchor="middle">REVE 본체는 고정</text>
<path class="edge" d="M190 85H240" marker-end="url(#arrow-history)"/>
<rect class="node-accent" x="250" y="52" width="260" height="66"/>
<text class="label" x="380" y="80" text-anchor="middle">조건 prompt + adapter</text><text class="label-muted" x="380" y="103" text-anchor="middle">장비·전극·샘플링 등 조건 반영</text>
<path class="edge" d="M510 85H560" marker-end="url(#arrow-history)"/>
<rect class="node" x="570" y="52" width="265" height="66"/>
<text class="label" x="702" y="80" text-anchor="middle">잠재변수 + 분류</text><text class="label-muted" x="702" y="103" text-anchor="middle">두 변형의 예측도 일치하도록 학습</text>
<rect class="node-warn" x="250" y="140" width="585" height="57"/>
<text class="label label-warn" x="542" y="164" text-anchor="middle">Wang·BETA의 기록된 수집 조건이 거의 같음</text>
<text class="label-muted" x="542" y="185" text-anchor="middle">조건 prompt의 이득을 분리해 검증하기 어려웠음</text>
<text class="label-strong" x="20" y="247">현재 v4 · 주파수 근거를 후보별로 보정</text>
<rect class="node-info" x="20" y="271" width="170" height="66"/>
<text class="label" x="105" y="299" text-anchor="middle">동일한 EEG 기록</text><text class="label-muted" x="105" y="322" text-anchor="middle">원본 또는 합성 잡음</text>
<path class="edge" d="M190 304H225V385H245" marker-end="url(#arrow-history)"/>
<path class="edge" d="M190 304H245" marker-end="url(#arrow-history)"/>
<rect class="node" x="250" y="271" width="260" height="66"/>
<text class="label" x="380" y="299" text-anchor="middle">고정 REVE 채널별 특징</text><text class="label-muted" x="380" y="322" text-anchor="middle">512차원 → 학습 투영</text>
<rect class="node" x="250" y="352" width="260" height="66"/>
<text class="label" x="380" y="379" text-anchor="middle">FBCCA + harmonic 특징</text><text class="label-muted" x="380" y="402" text-anchor="middle">후보별 파워·주변 대비·위상 안정성</text>
<path class="edge" d="M510 304H540V345H560" marker-end="url(#arrow-history)"/>
<path class="edge" d="M510 385H540V345H560" marker-end="url(#arrow-history)"/>
<rect class="node-accent" x="570" y="310" width="265" height="76"/>
<text class="label label-accent" x="702" y="338" text-anchor="middle">작은 보정 모듈만 학습</text><text class="label-muted" x="702" y="361" text-anchor="middle">후보 점수 수정 → 주파수 선택</text>
<text class="label-muted" x="20" y="455">현재 모델에는 초기의 조건 prompt·잠재변수 경로가 들어가지 않는다.</text>
</svg><figcaption>그림 6 · 위쪽은 초기 가설, 아래쪽은 실제 최신 SSVEP 모델이다. 현재 학습 파라미터는 약 2.9만 개다. EEG를 복원하는 잡음 제거기가 아니라 분류 점수를 수정하는 모듈이다.</figcaption></figure>
'''


EXTRA_CSS = '''
  article h1 {font-size:clamp(29px,3vw,40px);line-height:1.25;word-break:keep-all}
  article h2 {margin-top:62px} article p {word-break:keep-all;overflow-wrap:anywhere}
  .eyebrow {font-size:12px;color:var(--accent);font-weight:800;letter-spacing:.12em}
  .reading {display:flex;gap:8px;flex-wrap:wrap;margin:18px 0 24px}
  .reading a {padding:5px 10px;border:1px solid var(--border);border-radius:var(--radius);font-size:13px}
  .stats {grid-template-columns:repeat(2,minmax(0,1fr));margin-top:22px}
  .stat {border-top:3px solid var(--accent-line)} .stat strong {display:block;font-size:22px;color:var(--heading);line-height:1.35}
  .stat p {margin:5px 0 0;font-size:13px;color:var(--muted)}
  .table-wrap {overflow:auto;margin:16px 0;border:1px solid var(--border);border-radius:var(--radius)}
  .table-wrap table {margin:0;min-width:620px;font-size:13px}.table-wrap th {background:var(--surface)}
  .table-wrap td:first-child {font-weight:600} td small {display:block;color:var(--muted);font-weight:400}
  .caption {font-size:12.5px;color:var(--muted);margin-top:4px}
  .chart img {display:block;width:100%;height:auto;border-radius:3px}.chart {padding:12px}
  .ref {font-size:12px;white-space:nowrap}.pos {color:var(--ok);font-weight:700}.neg {color:var(--danger);font-weight:700}
  .method-id {font:11px var(--mono);color:var(--muted)}
  .phase {display:block;font-size:12px;color:var(--accent);margin-bottom:4px}
  .steps p {font-size:14px;margin:5px 0 0}.steps > li {padding-bottom:26px}
  .source-item {padding:14px 0;border-bottom:1px solid var(--divider);font-size:14px}
  .source-item strong {display:block}.source-item p {margin:4px 0;font-size:13px}
  .source-item code {font-size:11px;overflow-wrap:anywhere}
  .evidence-grid .card {font-size:14px}.evidence-grid strong {color:var(--heading)}
  .audit {font-size:13px;color:var(--muted)}
  @media(max-width:520px){.stats{grid-template-columns:1fr}.stat strong{font-size:21px}article h2{font-size:22px}.chart{padding:6px}}
  @media print {article details{break-inside:auto}article details>*{display:block}article h2{break-after:avoid}.table-wrap{overflow:visible}table{min-width:0!important}.chart{break-inside:avoid}a{color:inherit}.stats{grid-template-columns:1fr 1fr}}
'''


def build(output, template):
    early = read_csv(REPO / 'docs/kr/assets/overnight_20260902/ablation_summary.csv', '초기 ablation')
    follow = read_csv(REPO / 'docs/kr/assets/a4_harmonic_20260904/overnight_summary.csv', 'A4H 후속')
    v2 = read_csv(V2 / 'summary.csv', '다중 데이터 v2')
    v3 = read_csv(V3 / 'mean_results.csv', '후보별 보정 v3')
    ss = read_csv(V4 / 'ssvep/mean_summary.csv', 'SSVEP v4')
    personal = read_csv(V4 / 'ssvep/mean_personal_summary.csv', '개인 보정 v4')
    tasks = read_csv(V4 / 'tasks/mean_summary.csv', '별도 과제 v4')
    finished = json.loads((V4 / 'finished.json').read_text())
    assert finished['complete'] and finished['completed_fits'] == {'ssvep':18,'tasks':27}
    charts = prepare_figures(ss, personal, tasks, output)
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()
    revision = subprocess.check_output(['git','rev-parse','--short','HEAD'],cwd=REPO,text=True).strip()
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    title = 'Calibration-Free EEG · 연구 경과와 인계'
    lead = '조건을 알려주는 REVE에서 주파수 근거를 보정하는 모델까지. 무엇을 바꿨고, 무엇이 개선됐으며, 아직 무엇을 입증하지 못했는가.'
    parts = [f'''<header><div class="eyebrow">RESEARCH HANDOFF · 2026.08—2026.10</div>
<h1>{title}</h1><div class="meta">califreeEEG · {escape(branch)} · {stamp}<br>결과 기준: 2026-10-27 완료 실험 · 문헌 상태 재확인: 2026-11-25</div>
<p class="lead">{lead}</p></header>
<nav class="reading" aria-label="빠른 읽기"><a href="#overview">3분 개요</a><a href="#history">연구 흐름</a><a href="#registry">시도한 방법 전체</a><a href="#latest">최신 결과</a><a href="#limits">한계와 다음 결정</a></nav>
<div class="grid stats">
<div class="card stat"><span class="tag ok">확인된 진전</span><strong>일부 데이터의 해독 정확도 향상</strong><p>강한 기준 해독기 위에 작은 보정 모듈을 학습했다.</p></div>
<div class="card stat"><span class="tag warn">핵심 목표는 미입증</span><strong>물리적 보정·접촉 잡음 감소</strong><p>실제 착용·접촉 조건과 준비 시간의 감소를 측정하지 않았다.</p></div>
<div class="card stat"><span class="tag info">실제 사용한 백본</span><strong>공식 사전학습 REVE</strong><p>최근 실험은 본체 고정. SPERA는 연동 준비까지만 수행했다.</p></div>
<div class="card stat"><span class="tag plain">가장 최근 완료</span><strong>v4 · 45개 학습 비교</strong><p>SSVEP 18건 + 별도 과제 27건. 10월 27일 정상 종료했다.</p></div>
</div>
<h2 id="overview">1. 동료에게 먼저 전달할 결론</h2>
<p>최초 목적은 새 사용자의 준비 학습과 수집 조건 조정 부담을 줄이면서 EEG를 해석하는 것이었다. 이미 학습된 EEG 모델인 REVE에 수집 조건과 잡음 변화를 반영하는 작은 모듈을 붙이면, 적은 보정으로도 성능을 유지할 수 있는지 확인하고자 했다.</p>
<p>초기 REVE 분류기는 Wang 내부 검증에서는 학습됐지만 BETA로 옮기면 거의 무작위 수준이었다. 이후 알려진 자극 주파수와 배수 성분을 활용하고, 더 강한 CCA·FBCCA 기준과 비교하면서 연구의 초점이 바뀌었다. 현재는 <strong>주파수 해독 결과를 REVE 특징으로 보정하는 소형 모델</strong>이 중심이다.</p>
<p>최신 비교에서는 일부 데이터의 개인 보정 없는 해독 정확도가 올라갔다. 그러나 학습에서 제외한 데이터에서는 기준보다 낮고, 잡음 학습·데이터 확대·소량 보정이 항상 이롭지도 않았다. <strong>범용 calibration-free 모델을 완성했다거나, 실제 접촉 잡음을 흡수했다고 결론 낼 단계는 아니다.</strong></p>
{callout('이 페이지의 읽기 원칙', '서로 다른 시험 사용자·정답 수·시험 기록에서 나온 점수는 한 줄의 성능 성장 곡선으로 연결하지 않았다. 완료 결과, 중단된 시도, 구현만 된 항목, 앞으로의 제안을 구분했다.', 'warn')}
<h2 id="question">2. 원래 해결하려던 문제</h2>
<div class="grid evidence-grid"><div class="card"><strong>개인별 준비 학습을 줄인다</strong><p>새 사용자가 정답을 알고 바라보거나 수행한 EEG를 먼저 모아 모델을 보정하는 절차다. 같은 성능을 더 적은 정답 기록으로 유지하는 것이 목표다.</p></div><div class="card"><strong>센서 수집 조건 조정 부담을 줄인다</strong><p>전극 접촉·장비·착용 상태가 달라도 버티는 것이 목표다. 정답 기록을 안 쓰는 것과 센서 설치·접촉 조정을 안 하는 것은 서로 다른 주장이다.</p></div></div>
<p>기준 계획서는 8월 2일의 <code>calibration_free_eeg_codex_implementation_plan.md</code>(v4)다. 그 이전 계획서 원문을 새로 복원한 것은 아니며, 남아 있는 이 계획과 실제 산출물을 기준으로 경과를 재구성했다. {ref(1)}</p>
{table(['최초 연구 질문','계획한 검증','현재까지의 상태'],[
['수집 조건을 알려주면 도움이 되는가?','EEG-only / 데이터 ID / 실제 조건 prompt 비교','일부 대조군 실행. Wang·BETA의 기록된 조건이 같아 조건 정보만의 효과를 검증하기 어려웠다.'],
['잡음·채널·조건 결측을 견디는가?','잠재변수·두 변형의 일관성·채널/조건 stress','초기 일부 실행, 이후 Gaussian·한 채널 합성 잡음 비교. 실제 접촉·동작 잡음은 미검증.'],
['개인 보정이 덜 필요한가?','처음에는 클래스당 0/1/3/5개 보정','후속 실험에서 주로 0/1/2개와 동일 시험 기록 비교. 실제 기록 수와 준비 시간까지 확인해야 한다.'],
['환경이 바뀌어도 유지되는가?','Wang↔BETA, wearable wet↔dry','Wang→BETA 중심으로 진행 후 다중 데이터 확대. 역방향 체계적 반복·원래 wearable의 짝지은 wet↔dry 실험은 완료되지 않았다.']])}
<h2 id="terms">3. 입력·정답·방법을 짧게 이해하기</h2>
<p><strong>SSVEP는 데이터 수집 방식</strong>이다. 여러 선택지가 서로 다른 속도로 깜빡이고, 사람이 바라본 선택지의 리듬과 배수 리듬이 뒤통수 EEG에 나타난다. 이 프로젝트의 정답은 뇌파 자체의 모든 주파수가 아니라 <strong>바라본 자극 후보</strong>다.</p>
<p>Wang·BETA의 후보는 8.0, 8.2, …, 15.8 Hz의 40개다. EEG는 연속 파형을 시간에 따라 기록한 것이며, 이를 200 Hz로 맞춘다는 것은 1초에 200번 측정값을 둔다는 뜻이다. 200개의 정답이나 200 Hz 자극을 뜻하지 않는다.</p>
{table(['이름','무엇을 넣고 무엇을 내는가','이 연구에서의 역할'],[
['Harmonic / 배수 성분','예를 들어 12 Hz 후보에 대해 EEG의 12·24·36·48·60 Hz 근거를 합쳐 후보 점수를 계산한다.','학습 없는 초기 주파수 기준. 배수 성분을 활용하는 발상 자체는 기존 신호 해독 원리다.'],
['FFT / 파워','파형에 어떤 리듬이 얼마나 강한지 계산한다.','신호 분석 도구. 프로젝트의 harmonic은 후보 sin/cos 기준파에 직접 투영하므로 단순 FFT argmax와 완전히 같은 구현은 아니다.'],
['CCA','여러 채널 EEG와 후보별 기준파가 함께 얼마나 비슷하게 움직이는지 비교한다.','정답 학습 없이 주파수 선택. Harmonic보다 강한 기준으로 추가됐다.'],
['FBCCA','여러 주파수 구간에서 CCA를 계산해 결합한다.','현재 모델의 기본 해독 점수. 정답 후보별 작은 보정치를 그 위에 더한다.'],
['TRCA / 개인 템플릿','같은 사용자의 반복 기록에서 재현되는 패턴을 이용한다.','완성된 정식 TRCA 전면 비교는 확인되지 않았다. 후속 개인 템플릿 CCA 결합을 TRCA 재현이라고 부르면 안 된다.'],
['REVE','EEG 파형과 전극 위치 → 채널·시간 특징 → 프로젝트에서 붙인 분류기 또는 보정 모듈','사전학습 EEG 표현 모델. 본래 40개 자극 정답을 맞히도록 학습된 전용 해독기는 아니다.']])}
<p class="caption">초기 harmonic은 주로 뒤통수 8채널을 사용했다. 시각 유발 신호를 보기 좋은 영역을 고른 것이며 모든 EEG 문제에 대한 최적 채널 주장으로 확장할 수 없다. REVE 초기 입력은 위치가 없는 CB1·CB2를 뺀 62채널이었고, 후속 실험은 채널별 표현·유효 채널 마스크를 사용한다.</p>
<h2 id="architecture">4. 모델은 어떻게 바뀌었는가</h2>
<p>초기 <strong>조건 prompt</strong>는 장비·전극·샘플링 같은 정보를 숫자 벡터로 만들어 EEG 표현에 알려주는 경로다. <strong>Adapter</strong>는 REVE를 크게 바꾸지 않고 작업에 맞게 출력을 조정하는 작은 신경망이다. <strong>잠재변수</strong>는 기록마다 다른 잡음·조건의 영향을 별도의 숨은 값으로 설명하려는 장치였으며, 실제로 생리 신호와 잡음이 분리됐다고 검증한 것은 아니다. 두 변형의 <strong>일관성</strong> 학습은 같은 기록에 잡음을 넣어도 예측이 비슷하도록 유도한다.</p>
{ARCHITECTURE}
{table(['단계','고정한 부분','실제 학습한 부분','결합 방법'],[
['초기 A4','REVE 본체(별도 full-finetune 대조군 제외)','조건 encoder·prompt·adapter·잠재변수·분류기','REVE 특징을 조건 정보와 결합해 40개 점수 출력'],
['A4H additive','REVE + 고정 harmonic 기준파','A4 경로 + harmonic의 양의 크기 계수','40개 후보 각각의 REVE 점수와 harmonic 점수를 더함. concat 아님.'],
['Gated residual','REVE + harmonic','작은 gate·보정 분류 경로','harmonic을 기준으로 두고 표준화한 REVE 잔차의 영향 제한. 보조 손실도 함께 변경.'],
['C4 채널 근거','REVE + FBCCA','채널 비중 판단부 약 2,344개 파라미터','후보 점수의 채널별 근거를 다시 결합. CCA 입력 채널에 상수만 곱하는 방식은 쓰지 않음.'],
['v2 다중 데이터','REVE + FBCCA','채널 공통 소형 adapter 약 1,344개','정답 후보 수가 다른 데이터에도 공통 가중 모듈 사용'],
['v3·v4 후보별 보정','REVE + 주파수 특징 추출','후보·채널에 공유하는 비선형 scorer 약 28,723개','FBCCA 점수 + 후보별 잔차. REVE 512차원과 배수·주변 대비·위상 근거 반영.'],
['v4 별도 과제','REVE 평균 특징','과제별 선형 head 또는 외부 512→64→512 adapter+head','MI·암산 정답은 SSVEP와 섞지 않음. 4-class adapter 모델 약 68,164개.']])}
{callout('용어 혼동을 피하기', 'A4 full은 제안 구성요소를 모두 켰다는 의미다. REVE 전체 가중치를 학습한 별도 full-finetune 실험과 다르다. 최근 어댑터는 REVE 밖의 작은 판단부이며 LoRA도, 새 foundation model의 사전학습도 아니다.')}
<h2 id="history">5. 처음부터 지금까지의 흐름</h2>
<ol class="steps">
<li><span class="phase">08.02—09.01 · 계획과 실행 준비</span><strong>수집 조건과 잡음을 작은 모듈로 흡수하자는 가설</strong><p>주파수 정답 정렬, 사용자 분리, frozen REVE, metadata prompt, latent nuisance, 일관성 학습을 구현했다. Tiny 합성 신호 smoke는 실행 검사이며 실제 EEG 연구 성과로 계산하지 않는다. {ref(1)}</p></li>
<li><span class="phase">09.02—09.03 · 초기 A0–A4 계열</span><strong>Wang에서의 학습과 다른 데이터로의 전이는 달랐다</strong><p>A4의 Wang 검증 76.07%와 달리 BETA 시험은 2.83%였다. epoch 확대·본체 전체 학습·강한 채널 변형·메타데이터 없는 용량 대조군을 비교했다. 일부 실행은 세션 종료로 중단됐고 A4 시험은 뒤에 재개했다. {ref(2)}</p></li>
<li><span class="phase">09.03—09.04 · 규칙과 harmonic 결합</span><strong>알려진 40개 후보와 배수 주파수를 명시했다</strong><p>후보별 주파수 점수를 더한 A4H는 BETA 27.28%, 인위적 채널 손상 변형을 끈 조건은 34.88%였다. 둘 다 harmonic 단독 약 47.79%보다 낮았다. 혼합 데이터·큰 용량·소량 보정도 별도로 시도했다. {ref(3)}</p></li>
<li><span class="phase">09.05—09.06 · gate와 표현 진단</span><strong>학습 경로가 주파수 근거를 덮지 않도록 제한했다</strong><p>3회 평균 BETA는 additive 31.79%에서 gated 47.31%가 됐으나 harmonic 단독을 넘지 못했다. REVE 평균 특징·뒤통수 채널별 특징·EEGNet·CCA를 비교하며 기준과 표현을 재검토했다. {ref(4)} {ref(5)}</p></li>
<li><span class="phase">10.03 · 채널별 근거 C0–C4</span><strong>더 강한 FBCCA를 기준으로 학습의 추가 이득을 확인했다</strong><p>Wang→BETA에서 CCA 66.37%, FBCCA 79.52%였다. REVE 채널 비중 C4는 혼합 학습에서는 소폭 개선했지만 Wang 단독 전이에서는 기준보다 낮았다. {ref(6)}</p></li>
<li><span class="phase">10.13 · 잡음 adapter와 첫 데이터 확대</span><strong>실제 같은 EEG에 잡음을 넣고 두 경로를 다시 계산했다</strong><p>원본/10 dB/0 dB 학습을 비교하고 Nakanishi·Lee 일부를 추가했다. 효과는 작고 조건별로 달랐다. SPERA 연동을 준비했으나 사전학습 가중치를 확보하지 못해 연구 학습은 REVE로 계속했다. {ref(7)} {ref(8)}</p></li>
<li><span class="phase">10.21 · 후보별 비선형 보정 v3</span><strong>채널 비중만 바꾸는 작은 보정의 제한을 넘어 보려 했다</strong><p>후보별 harmonic·주변 주파수 대비·위상 안정성과 REVE를 함께 사용했다. 구형 gate, REVE 없음/축소/전체, 잡음·일관성 제거, 데이터 손실 가중을 42개 학습에서 비교했다. Lee 전체 확대는 flat 채널 검사에 막혔다. {ref(9)}</p></li>
<li><span class="phase">10.27 · 데이터 확대·개인 보정 v4</span><strong>Lee를 복구하고 보정 예산을 실제 개인 업데이트로 검증했다</strong><p>Lee 54명을 처리해 학습 사용자 6명 대 34명을 같은 시험 사용자에서 비교했다. 개인 템플릿과 실제 adapter 업데이트도 비교했다. 별도 MI·암산 과제를 포함해 45개 학습을 완료했다. {ref(10)} {ref(11)} {ref(12)}</p></li>
<li><span class="phase">현재 인계 시점</span><strong>해독 성능 개선과 최초 연구 목표의 간격을 확인해야 한다</strong><p>일부 분류 개선은 있지만 물리적 접촉 잡음·준비 시간 감소는 측정하지 않았다. 이 페이지는 기존 완료 결과의 재정리이며 새 실험 결과를 추가한 것은 아니다.</p></li>
</ol>
<h2 id="early">6. 초기 결과를 다시 읽기</h2>
{charts['early']}
{table(['비교','관측','허용되는 해석'],[
['A4 vs full-finetune','BETA 2.83% vs 2.55%; full-finetune train loss 약 0.00085','학습 loss가 작아도 전이가 보장되지 않았다. REVE 전체가 무용하다는 결론은 아님.'],
['조건 prompt vs 용량 대조','Wang 검증 A2 72.50% / no-metadata 72.98%','이 데이터·부분 실행에서는 조건 정보의 추가 이득을 확인하지 못했다.'],
['A4H vs harmonic','Wang 검증 81.96%인데 BETA 27.28%; harmonic 약 47.79%','source 검증 최고가 target 최고를 뜻하지 않는다.'],
['gated vs additive','BETA 3회 평균 47.31±0.59% vs 31.79±3.14%','harmonic 기준에 가깝게 회복했다. gate·정규화·보조 손실을 함께 바꿔 gate만의 효과는 미분리.'],
['뒤통수 채널별 표현 vs 평균','BETA 내부 선형 분류 41.96% vs 11.12% (seed 42)','평균화로 정보가 줄 가능성을 점검했다. 표현 차원도 달라 pooling만의 효과로 단정 불가.'],
['CCA 추가','Wang→BETA 66.37% (seed 42)','기존 harmonic만으로 학습 모델을 평가하기에는 비교 기준이 약했다.']])}
<p class="caption">초기 harmonic의 역방향 탐색도 있었다. BETA 검증에서 설정을 고른 뒤 Wang 전체를 시험한 값은 16.14%로, Wang→BETA의 47.79%와 달랐다. 양방향 일반화가 해결됐다는 결과는 아니며 역방향의 체계적인 후속 반복은 부족하다. {ref(2)}</p>
{callout('초기 보고서의 강한 표현을 그대로 계승하지 않는다', '이전 문서의 “핵심 병목 확인”이나 “목표 통과”는 현재 근거보다 강한 표현이었다. 원인 후보와 탐색적 결과로 한정한다. 주파수 규칙 부재·분포 차이·표현 손실은 함께 존재할 수 있으며 하나의 원인으로 확정되지 않았다.', 'warn')}
''']

    # All recorded initial runs, including time-limited and one-epoch pilots.
    initial_rows=[]
    for _, r in early.iterrows():
        state={'cutoff':'시간/세션 중단','cutoff_target_eval_completed':'학습 중단 · 시험 후속 완료',
               'finished':'종료','killed':'의도적 중단'}.get(r.wandb_state,r.wandb_state)
        label=f'{escape(r.variant)}<small>{escape(r.direction)} · 관측 {int(r.epochs_observed)} epoch</small>'
        link=f'<a href="{escape(r.wandb_url)}">{escape(r.wandb_id)}</a>'
        initial_rows.append([label, pct(r.best_val_accuracy),pct(r.test_accuracy),state,link])
    follow_rows=[[escape(r.label),pct(r.source_val_accuracy),pct(r.target_accuracy)] for _,r in follow.iterrows()]
    v2g=v2[v2.condition=='clean'].groupby(['protocol','method','dataset'])[['accuracy','fbcca_accuracy']].mean().reset_index()
    v2rows=[[('Wang+BETA만' if r.protocol=='wb_train' else '+ Nakanishi·Lee'),
             METHODS[r.method],DATASETS[r.dataset],pct(r.accuracy),delta(r.accuracy-r.fbcca_accuracy)]
            for _,r in v2g.iterrows()]
    v3rows=[]
    for (protocol,method), g in v3[v3.condition=='clean'].groupby(['protocol','method']):
        values=[pct(g[g.dataset==d].iloc[0].accuracy) for d in ORDER]
        v3rows.append(['Wang+BETA' if protocol=='wb' else '다중 데이터',
                       f'{METHODS[method]}<small class="method-id">{method}</small>',*values])
    diagnostics=[]
    for folder in ['decoder_diagnostics_v1','decoder_diagnostics_s123','decoder_diagnostics_s456']:
        diagnostics.append(read_csv(OLD / '20260906' / folder / 'summary.csv',folder))
    dg=pd.concat(diagnostics).groupby(['protocol','method','dataset']).accuracy.agg(['mean','std','count']).reset_index()
    drows=[[escape(r.protocol),escape(r.method),DATASETS[r.dataset],pct(r['mean']),
            f'{r["std"]*100:.2f}%p',int(r['count'])] for _,r in dg.iterrows()]

    parts.append(f'''
<h2 id="registry">7. 시도한 방법 전체 · 실행과 계획을 구분</h2>
<p>아래 목록은 보존된 보고서·집계 CSV에서 확인한 방법군이다. 설정만 존재하는 A1·A5, 원래 wearable 실험, SPERA scratch 학습, 정식 TRCA 전면 비교는 완료 실험으로 넣지 않았다. “중단” 결과에는 최종 시험이 없는 경우가 있다.</p>
<details><summary>① 초기 REVE ablation · 16개 보존 실행</summary><p>A0 분류기, A2 조건 정보, no-metadata 용량, strong 채널·잡음 변형, phase 일관성, A4 잠재변수, full-finetune, spectral 결합 및 BETA 내부 1-epoch 진단을 모두 포함한다. A1 데이터 ID 전용은 계획에 있었으나 이 완료 집계에는 없다. 서로 다른 관측 epoch를 동일 학습 예산의 엄밀한 ablation으로 취급하지 않는다.</p>{table(['방법 / 방향','source 검증','target 시험','상태','W&B'],initial_rows)}<p>이보다 앞선 A4 기록 <a href="{W}/runs/ennt166s">ennt166s</a>는 Wang 검증 7.68%, BETA 2.31%였다. 초기 실행 환경/학습 설정의 차이가 있어 단순한 구조 비교로 합치지 않는다. {ref(2)}</p></details>
<details><summary>② A4H · 배수 성분·채널 변형·결합 비중</summary>{table(['변경','Wang 검증','BETA 시험'],follow_rows)}<p>채널 손상 제거는 <strong>훈련 시 인위적 채널 dropout/subset 변형을 끈 것</strong>이다. 실측 불량 채널을 삭제했다는 뜻이 아니다. A2H clean은 잠재변수와 두-view 구성을 함께 꺼 한 요소 효과로 분해할 수 없다.</p><p>추가로 Wang+BETA 혼합·prompt/adapter/latent 용량 확대·강한 잡음 구성을 실행했다. 혼합 시험은 전체 65.46%, Wang 75.00%, BETA 58.30%였으며 개인 클래스당 1개 보정 후 BETA는 57.50%였다. Wang 단독→BETA 전체 시험과 다른 프로토콜이다. {ref(3)}</p></details>
<details><summary>③ Gated 잔차 · additive 대비 3회 비교</summary>{table(['seed','additive Wang 검증','gated Wang 검증','additive BETA','gated BETA'],[['42','74.82%','65.83%','34.88%','46.63%'],['123','58.63%','49.11%','31.90%','47.71%'],['456','58.27%','45.36%','28.61%','47.60%']])}<p>입력별 scalar gate를 작은 값에서 시작해 최댓값 0.35로 제한했다. harmonic 고정 비중·학습 점수 표준화·별도 분류 및 기준 예측과의 일치 손실을 함께 적용했다. 비학습 harmonic의 같은 시험 점수 반복은 독립 반복 증거가 아니다. {ref(4)}</p></details>
<details><summary>④ 표현·백본 진단 · harmonic / CCA / REVE mean / 채널별 REVE / EEGNet</summary><p>Wang 단독, BETA 단독, 혼합, Wang→BETA 프로토콜을 실행했다. 아래는 보존된 3개 seed 집계를 다시 평균한 값으로, 본문의 seed 42 예시와 구분한다. REVE는 고정했으며 EEGNet은 소형 task 모델을 직접 학습했다. 개인 head 50-step 고정 보정도 시험했으나 보정 설정의 최적화까지 의미하지 않는다.</p>{table(['프로토콜 ID','방법 ID','시험 데이터','정확도 평균','반복 표준편차','반복 수'],drows)}<p>{ref(5)}</p></details>
<details><summary>⑤ C0–C4 · 강한 주파수 기준 + 채널 근거</summary>{table(['방법','Wang→BETA 전체','혼합→BETA 새 사용자','혼합→Wang 새 사용자'],[['C0 CCA','66.37%','62.08%','60.63%'],['C1 FBCCA','79.52%','76.73%','72.30%'],['C2 고정 비중','78.64%','77.05%','72.52%'],['C3 EEG 요약 비중','75.69%','77.44%','73.12%'],['C4 REVE 비중','78.86%','77.87%','75.00%']])}<p>3회 평균. C3와 C4는 같은 크기의 판단부에 다른 입력 표현을 넣은 비교다. C4에 C3 특징을 추가한 것은 아니다. 입력 CCA 채널에 양의 상수를 곱하는 것만으로는 CCA 점수가 달라지지 않아 <strong>점수 결합 단계</strong>에서 비중을 바꿨다. 원본 일부 재처리·캐시 검사를 거친 v2가 완료 결과다. {ref(6)}</p></details>
<details><summary>⑥ 잡음 adapter v1 · 원본 학습 vs 잡음 혼합 학습</summary>{table(['조건 / 3회 평균','FBCCA','C4 원본 학습','C4 잡음 혼합 학습'],[['혼합 BETA · 원본','76.73%','77.95%','77.92%'],['혼합 BETA · 10 dB','64.72%','66.68%','66.92%'],['혼합 BETA · 0 dB','44.52%','45.67%','45.94%'],['혼합 Wang · 0 dB','34.60%','36.47%','38.27%'],['Wang→BETA · 원본','79.52%','78.77%','78.29%'],['Wang→BETA · 0 dB','51.12%','49.65%','47.68%']])}<p>12개 학습 = 두 학습 조건 × 혼합/전이 × 3회. 원본·10 dB·0 dB를 섞었지만 실제 접촉 잡음은 아니었다. 개인별 보정 0/40/80개도 시험했으며 효과는 작았다. {ref(7)}</p></details>
<details><summary>⑦ 다중 데이터 v2 · Nakanishi·Lee 일부 추가</summary><p>3개 방법 × 두 학습 데이터군 × 3회 = 18개 학습. 후보 수가 다른 데이터의 정답 번호를 섞지 않고 실제 Hz와 공유 adapter를 사용했다. 학습 업데이트 총량을 맞췄으므로 데이터 추가 시 기존 소스의 상대 노출도 달라진다.</p>{table(['학습 데이터','방법','시험 데이터','원본 정확도','동일 FBCCA 대비'],v2rows)}<p>잡음·개인 gradient 보정·개인 템플릿도 시험했다. 후속 v3와 달리 이 단계에는 이미 작은 adapter의 개인별 실제 업데이트 비교가 있었다. {ref(8)}</p></details>
<details><summary>⑧ 후보별 보정 v3 · 7가지 방법 × 두 데이터군 × 3회</summary><p>구형 양의 채널 가중치의 작은 보정량 제한, REVE의 무작위 축소, 후보별 배수 근거 부족을 원인 <strong>후보</strong>로 두고 설계를 확대했다. 전체 REVE 특징, REVE 없는 모델, 축소 특징, 원본만 학습, 잡음만 추가, 잡음+일관성, 소스 손실 가중을 비교했다. 아래는 원본 시험의 3회 평균이다.</p>{table(['학습 데이터','방법','Wang','BETA','Dong','Nakanishi','Lee','Kalunga'],v3rows)}<p>손실 가중은 EMA 위험도에 따라 비중을 조절한 heuristic이며 표준 group-DRO 전체 재현은 아니다. 과거 오류에 대한 낙관적 보정 한계 계산은 진단 도구일 뿐 달성 가능한 oracle 정확도나 독립 시험 성과가 아니다. v3의 개인 보정은 템플릿 결합이며 개인 gradient 업데이트는 하지 않았다. {ref(9)}</p></details>
<details><summary>⑨ 최신 v4 · 짝지은 데이터 확대 + 개인 보정 + 별도 EEG 과제</summary><p>SSVEP: Lee 6명/34명 소스군 × REVE 없음/REVE 원본/REVE 잡음·일관성 × 3회 = 18개 학습. 별도 과제: MI 두 개·암산 × 선형/adapter/adapter+잡음 × 3 초기값 = 27개 학습. 전체 45개가 종료됐다. 구체적 결과는 다음 절에 제시한다. {ref(10)} {ref(11)} {ref(12)}</p></details>
<details><summary>⑩ 준비·중단·미수행 항목</summary>{table(['항목','정확한 상태'],[['초기 세션 중단 실행','체크포인트·검증 기록이 있는 중단 실행. 시작도 못 한 dummy 실행만 있는 것이 아니며 target 미측정은 별도 표시.'],['C4 v1 입력 검사','학습 전 REVE 캐시 수치 검사에 실패. v2에서 재추출 후 완료.'],['다중 데이터 v1','잡음 후 정규화 절차를 수정한 v2와 구분. v1 준비 기록을 완료 성능으로 합치지 않음.'],['v3 Lee 전체 확대','42개 pilot는 완료. 이후 flat Lee channel 오류로 expanded 단계 차단. v4에서 복구.'],['SPERA','wrapper·입력 연동·smoke 준비. 공식 pretrained checkpoint를 이용한 연구 비교는 없음.'],['wearable wet↔dry / 정식 TRCA','parser 또는 계획은 있으나 완료된 핵심 비교 결과는 확인되지 않음.'],['온라인 무라벨 적응·episodic/meta-learning','후속 아이디어. 이미 검증한 방법으로 쓰지 않음.']])}</details>
<p class="caption">9월 4일 초기 재시도는 종료 가드 교체 중 중단돼 유효 r2 실행과 구분했다. Uniform 3-harmonic은 시작 제한 시각을 넘겨 실행하지 않았다. Pooled 60-epoch runtime pilot은 epoch 1에서 의도적으로 종료하고 25-epoch 구성으로 대체했다. 이들을 독립적인 완료 성능으로 중복 계산하지 않는다.</p>
<h2 id="datasets">8. 어떤 데이터를 왜 추가했는가</h2>
{table(['데이터','실제 수집/처리 범위','문제 / 정답 수','연구에서의 역할'],[
['Wang','34명 · 8,160개 기록','SSVEP · 40','초기 소스와 반복 사용자 평가. 원 공개 35명 중 35번 미사용.'],
['BETA','70명 · 11,200개','SSVEP · 40','초기 전체 전이 시험 → 이후 일부 사용자는 소스 학습, 나머지는 시험. 두 설정 혼동 금지.'],
['Nakanishi','10명 · 1,800개','SSVEP · 12','다른 후보 주파수·사용자 분포를 추가. 후보별 공유 모델 검증.'],
['Lee','초기 6명/1,200개 → 54명/10,800개','SSVEP · 4','두 세션 포함. v4 소스 6명/34명 비교, 나머지는 검증·시험.'],
['Dong','59명 · 9,440개','SSVEP · 40','실제 semi-dry 장비·코호트 변화. 같은 사람 wet↔dry의 통제 비교는 아님.'],
['Kalunga','12명 · 720개 active 기록','SSVEP · 3','소스 학습·정규화·검증에서 제외. rest 제외, 선택된 30 recording run 기준.'],
['PhysioNet MI','109명 · 9,837개','운동 상상 · 4','별도 과제 적응. SSVEP 주파수 정답과 합치지 않음.'],
['BNCI 2014-001','9명 · 5,184개','운동 상상 · 4','별도 과제·세션 간 개인 보정 검사.'],
['Mental arithmetic','36명 · 2,134개 창','휴식/암산 · 2','별도 과제. 불균형을 고려해 balanced accuracy도 사용.'],
['원래 wearable wet/dry','계획·parser 단계','SSVEP · 12','초기 핵심 계획이었으나 위 Dong으로 대체 검증했다고 볼 수 없음.']])}
<p>처음 Wang·BETA를 택한 이유는 둘 다 같은 40개 자극 주파수를 사용해 정답 정렬과 데이터 간 비교가 쉬웠기 때문이다. 하지만 전극·장비·reference의 기록값이 거의 같고 임피던스·재착용 정보는 누락되어 <strong>처음의 수집 조건 적응 가설을 식별하는 데는 부족했다.</strong></p>
<p>추가 데이터는 공개 원본을 받아 과제·후보 주파수·전극 이름·위치·샘플링을 정리한 것이다. SPERA 논문의 모든 코퍼스를 수집한 것은 아니며, 저장 예산 안에서 위 자료들을 사용했다. 데이터 형식을 맞춘 것 자체가 새로운 foundation model 사전학습은 아니다.</p>
{callout('새 데이터에서 주의한 것', '주파수 기준으로 라벨을 매핑하고, 정답 수가 다른 과제는 분리했다. 사용자별 학습/검증/시험을 나누고 통계는 학습 사용자에서만 계산했다. Lee의 실제 flat 채널은 0으로 두고 유효 마스크로 제외했다. 사람·기록 단위로 REVE 사전학습과 완전히 겹치지 않는지까지는 확인하지 못했다.', 'info')}
<h2 id="latest">9. 최신 결과 · 무엇이 얼마나 좋아졌는가</h2>
<p>v4 기준, 소스 학습에는 Wang·BETA·Nakanishi·Lee·Dong을 사용했다. Kalunga는 소스 학습에서 제외했다. 아래는 Lee 학습 사용자를 34명까지 쓴 조건의 <strong>개인 보정 없는 원본 EEG</strong> 정확도다. 각 데이터 내부에서 같은 시험 사용자·입력을 비교한다.</p>
{charts['latest']}
''')
    latest=[]
    for d in ORDER:
        g=ss[(ss.arm=='lee_all')&(ss.condition=='clean')&(ss.dataset==d)]
        m=g[g.method=='reve_candidate'].iloc[0]; n=g[g.method=='spectral_candidate'].iloc[0]
        latest.append([DATASETS[d],pct(m.fbcca_accuracy),pct(n.accuracy),pct(m.accuracy),
                       delta(m.accuracy-m.fbcca_accuracy),delta(m.accuracy-n.accuracy)])
    parts.append(table(['시험 데이터','FBCCA','후보 보정 / REVE 없음','REVE + 잡음·일관성','FBCCA 대비','REVE 없는 모델 대비'], latest,
        'SSVEP 사용자 분할·초기값 42/123/456의 평균. Kalunga는 이 연구의 소스 학습에서 제외됐지만 REVE 사전학습 데이터 목록에는 등장한다.'))
    noiserows=[]
    for d in ORDER:
        g=ss[(ss.arm=='lee_all')&(ss.condition=='gaussian')&(ss.dataset==d)]
        n=g[g.method=='reve_clean'].iloc[0];m=g[g.method=='reve_candidate'].iloc[0]
        noiserows.append([DATASETS[d],pct(m.fbcca_accuracy),pct(n.accuracy),pct(m.accuracy),delta(m.accuracy-n.accuracy)])
    parts.append(f'''<details><summary>잡음 학습은 실제로 도움이 됐는가 · 같은 10 dB 잡음 시험</summary>{table(['데이터','FBCCA','REVE / 원본만 학습','REVE / 잡음·일관성 학습','원본 학습 대비'],noiserows)}<p>두 모델은 학습의 잡음·일관성 구성이 다르며 이 둘을 동시에 바꾼 비교다. 항상 상승하지 않는다. v3의 원본/잡음-only/일관성 비교는 별도 ablation이며 v4와 캐시가 달라 숫자를 직접 이어 붙이지 않는다.</p></details>
{charts['expansion']}
<p>Lee 처리 문제를 해결해 전체 코호트를 사용 가능하게 만들었고, Lee 자체 새 사용자에서는 작은 개선이 있었다. 그러나 데이터 양을 늘리기만 하면 다른 데이터의 성능도 오를 것이라는 가정은 지지되지 않았다. v3→v4는 유효 채널 처리와 캐시가 바뀌므로, 데이터 확대의 효과는 <strong>v4 내부의 Lee 6명 대 34명 비교</strong>로 판단한다.</p>
<h3 id="budget">개인별 정답 기록을 얼마나 요구하는가</h3>
{charts['calibration']}
''')
    personalrows=[]
    counts={'wang':40,'beta':40,'dong2023':40,'nakanishi2015':12,'lee2019_ssvep':4,'kalunga2016':3}
    for d in ORDER:
        g=personal[(personal.arm=='lee_all')&(personal.method=='reve_candidate')&(personal.condition=='clean')&(personal.dataset==d)]
        values=[g[(g.strategy=='model')&(g.k==0)].iloc[0].accuracy]
        values += [g[(g.strategy=='model_gradient')&(g.k==k)].iloc[0].accuracy for k in [1,2]]
        personalrows.append([DATASETS[d],f'0 / {counts[d]} / {2*counts[d]}',*[pct(v) for v in values],delta(values[-1]-values[0])])
    parts.append(table(['데이터','사용자당 정답 기록 수','보정 없음','클래스당 1개','클래스당 2개','마지막−무보정'],personalrows,
        '동일한 query 기록에서 실제 개인 adapter gradient 업데이트를 평가했다. 최대 보정 자료는 미리 제외한다. Lee는 support session 1 → query session 2이므로 위 전체 시험 표와 분모가 다르다.'))
    parts.append(f'''<p>BETA와 Wang에서는 소량 보정으로 추가 상승했지만 Lee는 오히려 하락했다. “우리 무보정 모델이 같은 성능을 내는 데 기존 방법보다 정답 기록을 얼마나 덜 요구하는가”는 사전에 정한 성능 기준·강한 개인 보정 기준·불확실성으로 확인해야 한다. 현재 곡선만으로 모든 사용자에 대한 보정 절감률을 확정하지 않는다.</p>
<h3 id="other-tasks">SSVEP 밖에서도 같은 방법이 통했는가</h3>
{charts['tasks']}
''')
    taskrows=[]
    for d in ['physionet_mi','bnci2014_001','mental_arithmetic']:
        g=tasks[(tasks.dataset==d)&(tasks.condition=='clean')]
        taskrows.append([DATASETS[d],*[pct(g[g.method==m].iloc[0].balanced_accuracy)
                                      for m in ['linear_clean','adapter_clean','adapter_noise']]])
    parts.append(table(['별도 과제','선형 분류기','원본 adapter','잡음 adapter'],taskrows,
        '지표: balanced accuracy. 초기값만 3회 반복했다. 2-class와 4-class의 수치를 서로 순위 비교하지 않는다.'))
    parts.append(f'''
<h2 id="protocol">10. 평가와 잡음 학습을 어떻게 했는가</h2>
<div class="grid evidence-grid"><div class="card"><strong>Validation</strong><p>학습에 없는 사용자에서 학습 종료·체크포인트·개인 보정 단계를 고른다. 최근 SSVEP는 Wang+BETA 검증 사용자의 원본/잡음 평균으로 선택했다.</p></div><div class="card"><strong>Test</strong><p>선택한 모델을 별도 사용자에서 평가한다. Wang 단독→BETA 전체 시험과 BETA 일부 사용자를 학습한 후 다른 BETA 사용자를 시험하는 것은 다른 질문이다.</p></div><div class="card"><strong>Zero-shot의 범위</strong><p>여기서는 주로 새 사용자의 정답 기록 없이 추론한다는 뜻이다. 사용자가 새로워도 해당 데이터셋은 소스에 있을 수 있고, backbone이 사전학습에서 봤을 수도 있다.</p></div><div class="card"><strong>개인 보정</strong><p>정답이 있는 support만 사용해 작은 adapter를 갱신하거나 개인 템플릿을 결합한다. 모든 예산에서 같은 query를 시험하고 query 정답으로 업데이트하지 않는다.</p></div></div>
<p>최근 SSVEP는 200 Hz의 2초 파형을 사용한다. Gaussian 조건은 전체 채널에 10 dB 잡음을, channel 조건은 뒤통수 한 채널에 −5 dB·다른 채널에 20 dB 잡음을 더한다. REVE와 주파수 경로 모두 <strong>같은 변형 EEG에서</strong> 다시 계산한다. v4는 원본과 변형의 정답 분류 손실에 예측 일관성 손실 0.05를 추가한다.</p>
<p>잡음 창은 trial마다 결정적으로 생성·캐시한 것이며 epoch마다 무한히 새로운 잡음은 아니다. 최신 실험은 채널을 일부러 삭제하지 않는다. 잡음 후 정규화·clip을 적용하며, 실측 접촉 불량·안구·근육·움직임 파형을 학습한 것은 아니다. REVE 본체는 계속 고정돼 있다.</p>
<p>SSVEP 3회 반복은 사용자 분할과 초기값을 함께 바꿨다. MI·암산 3회는 고정 사용자 분할에서 초기값만 바꿨다. seed 42는 난수 재현용 번호일 뿐 사람 42번이나 특수한 학습 방식이 아니다.</p>
<details><summary>세션·누수·전처리에서 남는 주의점</summary><p>사용자 중복, support/query 중복과 같은 시험 기록 유지 여부를 점검했다. Lee는 공식 두 세션을 분리했고 BNCI 개인 보정도 session 1→2로 비교했다. PhysioNet은 같은 사람 내 분리이며 새로운 방문 검증이 아니다. 암산은 앞 구간 support·뒤 구간 query와 간격을 두었으나 다른 날짜가 아니다. Kalunga 파일 번호를 별도 날짜로 해석하지 않는다.</p><p>소스 통계·체크포인트는 학습/검증 사용자에서만 구했다. 그러나 공개 시험 결과를 여러 차례 보고 다음 설계를 정했으므로 전체 과정은 탐색적 연구다. 오프라인 zero-phase 필터도 사용하므로 “2초 창”을 실제 온라인 지연 2초의 입증으로 쓰지 않는다. 개인별 원본 식별자를 데이터셋 간에 완전히 대조한 것은 아니다.</p><p>Lee의 174개 trial에서 flat 채널 175개를 확인하고 0+mask로 보존했다. 해당 invalid 채널은 REVE context·점수 계산·attention에서 제외했다. 전체 trial/사용자를 없애거나 평평한 신호를 증폭해 복구한 것은 아니다. v4는 데이터별 실제 없는 정규 채널도 마스킹하므로 v3와 캐시가 다르다.</p></details>
<h2 id="limits">11. 무엇이 문제였고 무엇은 아직 모르는가</h2>
{table(['관측 사실','가능한 설명','아직 단정할 수 없는 것'],[
['Wang 검증이 높아도 BETA 전이는 낮았음','데이터 분포 차이, 표현·주파수 정밀도, source 특화 분류 경로의 영향','단순 과적합 하나가 유일한 실패 원인이라는 주장'],
['harmonic·CCA·FBCCA가 강한 기준이었음','SSVEP는 알려진 주파수·배수·채널 상관을 직접 이용할 수 있는 문제','기존 신호 해독 원리를 추가한 것 자체가 새 연구 기여라는 주장'],
['작은 채널 비중 보정의 이득은 제한적','기준 점수를 뒤집을 보정 범위가 작거나 요약 표현이 부족했을 가능성','크기만 늘리면 범용 성능이 해결된다는 주장'],
['후보별 보정은 일부 데이터에서 개선','후보별 harmonic·위상·REVE 근거를 사용하는 표현이 유리할 가능성','개선 전체가 REVE만의 효과라는 주장'],
['데이터 확대·잡음 학습은 일관된 상승이 아님','소스 노출·후보/장비 차이·합성 잡음의 한계가 함께 작용 가능','다른 데이터는 쓸모없거나 잡음 학습은 항상 나쁘다는 주장'],
['최신 모델에서 초기 조건 prompt·latent는 빠짐','더 강한 해독 기준을 먼저 확보하는 쪽으로 실험 초점 이동','최초 조건 적응·nuisance 분리 가설을 완수했다는 주장'],
['실제 접촉 잡음·시간 절감 측정 없음','오프라인 공개 데이터와 합성 변형 중심으로 진행','센서 설치/물리 calibration 감소, 실제 잡음 흡수 완료라는 주장']])}
{callout('사전학습 데이터 중복은 별도의 제한이다', 'REVE 논문 부록 B는 Lee2019SSVEP·Nakanishi2015·Kalunga2016을 사전학습 목록에 명시한다. 따라서 이 자료들은 “REVE가 전혀 보지 않은 데이터셋” 검증으로 부를 수 없다. 개별 기록의 정확한 중복은 미확인이다. Wang·BETA·Dong이 같은 이름으로 명시되지 않았다는 이유만으로 비중복을 보장할 수도 없다. <a href="https://arxiv.org/html/2510.21585v1#Sx2">REVE 논문 부록 B</a>', 'warn')}
<p>PhysioNet MI·BCIC-IV-2a·암산은 REVE 논문의 downstream 평가에 등장한다. 논문은 downstream에 사용한 기록을 사전학습에서 제외했다고 설명한다. 이를 SSVEP 사전학습 목록과 같은 의미로 혼동하지 않는다. 다만 우리 분할·창·학습 설정이 논문 프로토콜과 같지 않아 논문 성능과 직접 우열을 비교할 수는 없다. <a href="https://arxiv.org/html/2510.21585v1#S3.SS1.SSS1">REVE §3.1.1</a></p>
<h3 id="spera">SPERA는 실제로 사용했는가</h3>
<p>공식 코드 연동과 adapter 실험 준비는 했으나 <strong>공식 pretrained SPERA로 학습·평가한 결과는 없다.</strong> 11월 25일 다시 확인한 공식 README도 저장소에 pretrained weights가 포함되지 않으며 quickstart는 무작위 Tiny 모델이라고 설명한다. 이 확인만으로 다른 모든 채널의 공개 여부나 미공개 이유까지 단정하지 않는다. 실제 checkpoint 확보 전에는 REVE 대비 우수성을 본 프로젝트 결과처럼 쓰지 않는다. <a href="https://github.com/sees4321/SPERA_EEG#quickstart">SPERA 공식 저장소</a></p>
<h2 id="next">12. 다음 연구의 방향 · 제안, 미실행</h2>
<ol class="steps"><li><strong>주장을 하나씩 나눠 성공 기준을 정한다</strong><p>① 개인 정답 기록 감소 ② 실제 수집 조건 변화 견딤을 분리한다. 요구 정확도에서 필요한 기록 수·시간과 낮은 성능 사용자의 결과를 기준으로 삼는다.</p></li>
<li><strong>이미 강한 개인 보정 기준과 같은 예산으로 비교한다</strong><p>FBCCA 무보정뿐 아니라 검증에서 설정한 개인 템플릿·정식 TRCA 계열과 비교한다. 같은 사용자·같은 시험 기록·같은 정답 기록 수를 유지하고 사용자 단위 불확실성을 제시한다.</p></li>
<li><strong>최초의 조건·잡음 가설을 실제 자료로 시험한다</strong><p>같은 사람의 정상/나쁜 접촉 또는 wet/dry·재착용 기록과 조건 정보를 확보한다. 안전한 정상 착용 기준과 비교해 물리적 조정 부담이 줄었는지 측정한다. 단순 Gaussian 확대만으로 대체하지 않는다.</p></li>
<li><strong>작은 구조 변경을 분리해 재검증한다</strong><p>후보별 보정에서 REVE 유무·잡음·일관성을 분리하고, 원래 metadata/latent를 다시 넣을 경우 조건 정보가 실제로 변하는 데이터에서 검증한다. 현재 최고 수치를 다음 데이터의 보장치로 삼지 않는다.</p></li>
<li><strong>새 외부 시험과 백본 출처를 고정한다</strong><p>반복 개발에 쓰지 않은 사용자·장비·날짜를 확보하고 backbone 사전학습 출처를 조사한다. SPERA는 공식 pretrained checkpoint 확보와 입력 검증 이후 동일 프로토콜의 별도 비교로 진행한다.</p></li></ol>
{callout('동료와 먼저 합의할 질문', '이번 연구의 주된 기여를 “적은 개인 정답 기록”으로 좁힐지, “실제 접촉 조건 변화”까지 포함할지 결정해야 한다. 전자는 현재 자산으로 후속 비교를 설계할 수 있고, 후자는 조건이 기록된 짝지은 실제 수집 자료가 필요하다.')}
<h2 id="sources">13. 근거와 재현 경로</h2>
<p>이 페이지의 수치는 보존된 CSV·완료 기록에서 가져왔다. 공개 페이지에는 집계 결과와 방법 설명만 포함한다. EEG 원본·모델 가중치·개인 기록·인증 정보는 제공하지 않는다. W&B는 프로젝트 열람 권한이 필요할 수 있다.</p>
''')
    sources=[
        (1,'초기 계획·준비도','calibration_free_eeg_codex_implementation_plan.md; docs/kr/model_training_feasibility_report.md',
         '원래 질문과 모델·평가 계획을 정의했다. 구현 체크와 실제 완료 실험을 구분해야 한다.'),
        (2,'초기 ablation','docs/kr/overnight_ablation_report_20260902.md; assets/overnight_20260902/ablation_summary.csv',
         'epoch·조건 정보·용량·강한 변형·full-finetune·초기 spectral 시도를 기록했다. 중단된 실행이 포함된다.'),
        (3,'A4H 후속','docs/kr/a4_harmonic_followup_report_20260903.md; a4_harmonic_followup_summary_20260904.html',
         '규칙 명시·harmonic 결합과 배수/채널/scale 비교, 혼합 데이터·개인 보정을 정리했다.'),
        (4,'Gated 비교','docs/kr/gated_residual_results_20260906.md',
         '3회 gated/additive 비교. 더하기 경로의 영향 제한이 harmonic 수준으로 회복했으나 기준을 넘지는 못했다.'),
        (5,'표현·기준 진단','docs/kr/decoder_diagnostics_results_20260906.md; 20260906/decoder_diagnostics_{v1,s123,s456}/summary.csv',
         '평균/채널별 REVE·EEGNet·harmonic·CCA 및 개인 보정 비교. 본 페이지는 후속 반복 집계도 사용했다.'),
        (6,'채널 근거 C0–C4','docs/kr/channel_evidence_ablation_20261003.md; 20261003/channel_evidence_v2',
         '강한 FBCCA 기준, 고정/EEG/REVE 비중, 혼합·전이 및 개인 보정 평가를 정리했다.'),
        (7,'잡음 adapter','docs/kr/calibration_noise_adapter_plan_20261013.md; 20261013/calibration_noise_adapter_v1',
         '원본·10 dB·0 dB 학습과 시험. 효과는 일부 조건에서 작고 전이에서는 하락했다.'),
        (8,'첫 다중 데이터 실험','docs/kr/multidataset_calibration_plan_20261013.md; 20261013/multidataset_calibration_v2',
         'Nakanishi·Lee 일부 추가, 서로 다른 후보 수의 공통 보정 모듈, 개인 gradient/템플릿 비교.'),
        (9,'후보별 보정 v3','configs/experiments/transfer_v3_20261021.json; 20261021/transfer_v3/pilot/{mean_results.csv,finished.json}',
         '7가지 방법·두 소스군·3회. pilot 42개는 완료했고 전체 Lee 확대 단계는 flat 채널 검사에서 중단됐다.'),
        (10,'최신 설계와 완료 확인','configs/experiments/calibration_transfer_v4_20261027.json; 20261027/calibration_transfer_v4/finished.json',
         '45개 학습이 2026-10-27 14:51 KST 완료됐다. 캐시·유효 채널·짝지은 데이터군·개인 보정 프로토콜을 명시했다.'),
        (11,'최신 SSVEP 집계','20261027/calibration_transfer_v4/ssvep/{mean_summary.csv,mean_personal_summary.csv}',
         '사용자 분할·초기값 3회 평균. 전체 시험과 개인 보정 시험의 분모는 다르다.'),
        (12,'별도 EEG 과제 집계','20261027/calibration_transfer_v4/tasks/{mean_summary.csv,mean_personal_summary.csv}',
         '고정 사용자 분할에서 3 초기값. 불균형을 고려해 balanced accuracy를 보고했다.'),
    ]
    for n,name,files,abstract in sources:
        parts.append(f'<div class="source-item" id="source-{n}"><strong>[{n}] {name}</strong>'
                     f'<p>{abstract}</p><code>{escape(files)}</code></div>')
    parts.append(f'''<h3 id="tracking">대표 W&B 기록</h3>{table(['단계','열람 링크','읽을 때의 주의점'],[
['초기 A4',f'<a href="{W}/runs/ekxce0bt">ekxce0bt</a>','Wang source 검증 최고 ≠ BETA 전이 성능'],
['A4H',f'<a href="{W}/runs/bch86uil">bch86uil</a>','Wang 검증 81.96%, BETA 시험 27.28%'],
['gated seed 42',f'<a href="{W}/runs/vtqdoxye">vtqdoxye</a>','단일 seed보다 세 반복 보고서를 함께 확인'],
['C4 혼합 seed 42',f'<a href="{W}/runs/hpumvoyh">hpumvoyh</a>','정확한 ID는 아래 검증된 보고서 링크를 우선'],
['v3 다중 REVE seed 42',f'<a href="{W}/runs/j6natdk9">j6natdk9</a>','pilot이며 전체 Lee 확대 완료를 뜻하지 않음'],
['v4 Lee 전체 REVE seed 42',f'<a href="{W}/runs/i1ztol5a">i1ztol5a</a>','validation/accuracy는 Wang+BETA 소스 검증 평균'],
['v4 반복 seed 123 / 456',f'<a href="{W}/runs/87erzetq">87erzetq</a> · <a href="{W}/runs/6ix2neov">6ix2neov</a>','개인 보정 결과는 summary의 personal/... 키'],
])}<p class="caption">W&B 프로젝트: <a href="{W}">calibration-free-eeg</a>. v4 그룹: <code>20261027_calibration_transfer_v4</code>. validation/accuracy 한 장은 학습 경과를 설명하지만 calibration 감소를 입증하는 그림은 아니다.</p>
<details><summary>집계 입력의 지문과 현재 코드 상태</summary>
<p>저장소 기준 commit은 <code>{revision}</code>이며 후속 실험 코드에는 미커밋 변경이 있다. commit 하나만 clone하면 현재 결과를 모두 재현할 수 있다는 뜻이 아니다. 실험별 설정·완료 기록·체크포인트·분리 목록과 실행 당시 코드 지문을 함께 보존해야 한다.</p>
''')
    # Use the identifier from the audited source document, without hand-transcribing it.
    c4doc=(REPO / 'docs/kr/channel_evidence_ablation_20261003.md').read_text()
    c4match=re.search(r'\[혼합 C4 첫 반복\]\((https://wandb\.ai/[^)]+)\)',c4doc)
    if c4match:
        parts[-1]=parts[-1].replace(W+'/runs/hpumvoyh',c4match[1]).replace('hpumvoyh',c4match[1].rsplit('/',1)[-1])
        parts[-1]=parts[-1].replace('정확한 ID는 아래 검증된 보고서 링크를 우선','혼합 학습의 새 사용자 시험이며 전이 시험과 구분')
    parts.append(table(['입력 집계','파일','행 수','SHA-256 앞 16자리'],[
        [escape(label),escape(meta['file']),meta['rows'],f'<code>{meta["sha256"][:16]}</code>']
        for label,meta in SOURCES.items()]))
    parts.append('''<p>BNCI 산출물 일부 split.csv에는 split 열이 없어 해당 파일만으로 완전한 재현 설명이 되지 않는다. 실제 loader가 사용한 processed split.npy와 설정을 함께 보존해야 한다. 개별 사용자 EEG나 체크포인트는 이 공개 서버에서 제공하지 않는다.</p></details>
<p class="audit">작성 원칙: 좋은 결과만 고르지 않음 · 미측정은 미측정으로 표시 · 과제/후보 수/분모가 다른 점수의 직접 비교 금지 · 원인 가설과 검증 사실을 구분 · 후속 계획은 미실행으로 표시.</p>''')

    body='\n'.join(parts)
    html=template.read_text()
    html=re.sub(r'(?s)(<article>).*?(</article>)',lambda m:m[1]+'\n'+body+'\n'+m[2],html,count=1)
    for key,value in {'{{제목}}':title,'{{repo}}':'califreeEEG','{{branch}}':branch,
                      '{{YYYY-MM-DD HH:MM}}':stamp,'{{이 그림이 답하는 질문과 결론 한두 문장.}}':lead}.items():
        html=html.replace(key,escape(value))
    html=html.replace('</head>',f'<style id="research-history-style">{EXTRA_CSS}</style>\n</head>',1)
    if '{{' in html: raise ValueError('Unfilled template placeholder')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html)
    manifest=output.parent / 'research-history-provenance.json'
    manifest.write_text(json.dumps({'generated':stamp,'revision':revision,'sources':SOURCES,
                                    'latest_complete':finished},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'html':str(output),'bytes':output.stat().st_size,'sources':len(SOURCES),
                      'figures':len(charts)},ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--template',type=Path,required=True)
    args=parser.parse_args()
    build(args.output.resolve(),args.template.resolve())
