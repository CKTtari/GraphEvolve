"""Offline HTML monitor for one GraphEvolve project/session.

The page deliberately has no CDN dependency.  It can be opened directly from
the filesystem while a run is paused or after it finishes.
"""

from __future__ import annotations

import json
import math
import re
from html import escape
from pathlib import Path
from typing import Any

from ._version import __version__


def score_summary(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Separate forward-stream results from the best same-window measurement."""
    stream = payload.get('stream_progress') or {}
    aggregate = stream.get('aggregate') or {}
    cards = []
    if aggregate.get('rank_ic') is not None:
        cards.append({'key': 'stream_rank_ic', 'label': '全时间流 RankIC',
                      'value': aggregate['rank_ic'],
                      'detail': f"已结算 {aggregate.get('scored_dates', 0)} 个预测日"})
    if aggregate.get('rank_icir') is not None:
        cards.append({'key': 'stream_rank_icir', 'label': '全时间流 RankICIR',
                      'value': aggregate['rank_icir'], 'detail': '逐日 RankIC 均值 / 样本标准差（未年化）'})
    if stream and 'maximize_metric' in stream:
        nodes = [node for node in payload.get('method_graph', {}).get('nodes', [])
                 if node.get('node_type') == 'outcome' and node.get('result_kind', 'experiment') == 'experiment'
                 and node.get('status') != 'failed' and isinstance(node.get('metric'), (int, float))
                 and math.isfinite(node['metric'])]
        if nodes:
            latest = max(node.get('evaluation_context', {}).get('available_at', '') for node in nodes)
            current = [node for node in nodes
                       if node.get('evaluation_context', {}).get('available_at', '') == latest]
            # Different protocol IDs on the same date still describe different
            # comparisons. Use the latest recorded protocol, never pool them.
            condition = current[-1].get('evaluation_context', {})
            current = [node for node in current if node.get('evaluation_context', {}) == condition]
            best = (max if stream['maximize_metric'] else min)(current, key=lambda node: node['metric'])
            cards.append({'key': 'validation_best', 'label': '最近研究窗口最佳 ' + stream.get('metric_name', '主指标'),
                          'value': best['metric'], 'variant_id': best.get('variant_id', best.get('id')),
                          'detail': f"{condition.get('evaluation_start', '?')} 至 {condition.get('evaluation_end', '?')}"})
    elif payload.get('project', {}).get('incumbent_metric') is not None:
        cards.append({'key': 'validation_best', 'label': '当前最佳研究分数',
                      'value': payload['project']['incumbent_metric'], 'detail': '当前评测条件下的最佳有效版本'})
    return cards


def decision_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconstruct what was presented/proposed, without inventing an LLM ranking."""
    artifacts = {item['id']: item for item in payload.get('artifacts', []) if item.get('id')}
    context = {}
    completed = 0
    stage = None
    result = []
    for event in payload.get('events', []):
        data = event.get('payload', {})
        if event.get('stage_index') != stage:
            completed = 0
            context = {}
            stage = event.get('stage_index')
        if event['kind'] == 'research_context':
            context = artifacts.get(data.get('artifact_id'), {}).get('payload', {}).get('context', {})
        elif event['kind'] == 'iteration_finished' and data.get('completed_research', True):
            completed += 1
        elif event['kind'] == 'research_action_started' and data.get('action') in {'probe', 'experiment'}:
            action = artifacts.get(data.get('action_id'), {}).get('payload', {}).get('decision')
            if action is None:
                continue
            rows = []
            omitted = 0
            pending = context.get('pending', [])
            for item in pending if isinstance(pending, list) else []:
                if 'change' not in item:
                    omitted += int(item.get('omitted', 0))
                    continue
                rows.append({'candidate': item['change'], 'source': '历史候选',
                             'candidate_id': item.get('candidate_id'),
                             'priority': item.get('advisory_priority'),
                             'selected': item.get('candidate_id') == action.get('candidate_id')})
            for index, candidate in enumerate(action.get('candidates', [])):
                rows.append({'candidate': candidate, 'source': '本次新增', 'priority': None,
                             'selected': action.get('selected_index') == index})
            if action.get('candidate_id') and not any(row['selected'] for row in rows):
                rows.append({'candidate': {'title': action['candidate_id']}, 'source': '按 ID 选择',
                             'candidate_id': action['candidate_id'], 'priority': None, 'selected': True})
            if rows:
                result.append({'iteration': completed + 1, 'action_index': data.get('action_index'),
                               'stage_index': event.get('stage_index'),
                               'action_id': data.get('action_id'), 'reason': action.get('reason', ''),
                               'rows': rows, 'omitted': omitted})
    return result


def graph_display(payload: dict[str, Any]) -> dict[str, Any]:
    """Annotate presentation without changing stored graph identities or relations."""
    methods = payload.get('method_graph', {})
    stages = {row.get('session_id'): row.get('index') for row in payload.get('research_stages', [])}
    action_stages = {event.get('payload', {}).get('action_id'): event.get('stage_index')
                     for event in payload.get('events', []) if event.get('stage_index')}

    def annotate(node, memory=False):
        node = dict(node)
        stage = re.fullmatch(r'review-(\d+)', (node.get('evaluation_context') or {}).get('stage_id', ''))
        index = int(stage[1]) if stage else stages.get(node.get('session_id')) or action_stages.get(node.get('action_id'))
        if node.get('node_type') == 'proposal':
            kind = '候选设想'
        elif node.get('result_kind') == 'research_revision':
            kind = '研究规则修订'
        elif node.get('relation') == 'forward_evaluation':
            kind = '前向反馈'
        elif node.get('measurement_source_variant_id'):
            kind = '原码复测'
        elif node.get('result_kind') == 'probe':
            kind = '短试 / 比较'
        else:
            kind = '验证结果' if memory else '已执行版本'
        context = node.get('evaluation_context') or {}
        node.update(display_kind=kind, display_stage=index,
                    display_round=(f'检查点 {index} · ' if index else '')
                    + (f'第 {node["iteration"]} 轮' if node.get('iteration') is not None else kind),
                    display_period=' 至 '.join(context.get(key, '') for key in
                                               ('evaluation_start', 'evaluation_end')).strip(' 至'))
        if node.get('relation') == 'forward_evaluation':
            node['display_round'] = '反馈截至 ' + context.get('evaluation_end', context.get('available_at', '未知'))
        return node

    method_nodes = [annotate(node) for node in methods.get('nodes', [])]
    lookup = {str(node.get('id', node.get('variant_id'))): node for node in method_nodes}
    for edge in methods.get('edges', []):
        if edge.get('relation') == 'executed_as' or edge.get('edge_type') == 'execution':
            proposal, outcome = lookup.get(str(edge.get('source'))), lookup.get(str(edge.get('target')))
            if proposal and outcome and proposal.get('display_stage') is None:
                proposal['display_stage'] = outcome.get('display_stage')
                proposal['display_round'] = outcome['display_round']
    memory = payload.get('memory_graph', {})
    deployment = (payload.get('stream_progress') or {}).get('deployment') or {}
    recipe = deployment.get('recipe_variant_id')
    selected = lookup.get(str(recipe), {})
    return {**payload, 'method_graph': {**methods, 'nodes': method_nodes},
            'memory_graph': {**memory, 'nodes': [annotate(node, True) for node in memory.get('nodes', [])]},
            'deployment_summary': {**deployment, 'title': selected.get('title', ''),
                                   'role': '实际用于逐日预测' if recipe else '尚未部署'}}


def research_metric_series(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep remeasurements visible and identify the conditions of each score."""
    nodes = payload.get('method_graph', {}).get('nodes', [])
    lookup = {str(node.get('id', node.get('variant_id'))): node for node in nodes}
    rows: dict[str, dict[str, Any]] = {}

    def add(node, metric, iteration, stage, identifier, decision):
        if not isinstance(metric, (int, float)) or not math.isfinite(metric):
            return
        context = node.get('evaluation_context') or {}
        rows[identifier] = {
            'iteration': iteration, 'stage_index': stage, 'metric': metric,
            'variant_id': identifier, 'decision': decision,
            'measurement_kind': '原码复测' if node.get('measurement_source_variant_id') else '新实验',
            'evaluation_context': context,
            'comparison_key': json.dumps([stage, context], sort_keys=True, ensure_ascii=False),
        }

    for index, event in enumerate(payload.get('events', [])):
        data = event.get('payload', {})
        if event.get('kind') != 'iteration_finished' or data.get('completed_research') is False:
            continue
        identifier = str(data.get('variant_id') or f'event-{index}')
        node = lookup.get(identifier, {})
        add(node, data.get('metric'), data.get('iteration'),
            event.get('stage_index', node.get('display_stage')), identifier, data.get('decision', ''))
    # Remeasurement is an autonomous research action, not iteration_finished.
    # Its evidence must still be shown alongside experiments in the same window.
    for node in nodes:
        if node.get('measurement_source_variant_id') and node.get('status') != 'failed':
            identifier = str(node.get('id', node.get('variant_id')))
            add(node, node.get('metric'), node.get('iteration'), node.get('display_stage'),
                identifier, node.get('status', ''))
    return sorted(rows.values(), key=lambda row: (row.get('stage_index') or 0, row.get('iteration') or 0))


def write_dashboard(target: str | Path, payload: dict[str, Any]) -> Path:
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**graph_display(payload), 'decision_candidates': decision_candidates(payload),
               'score_summary': score_summary(payload)}
    payload['research_metric_series'] = research_metric_series(payload)
    score_html = ''.join(
        '<div class="card"><div>' + escape(card['label']) + '</div><strong class="score-headline">'
        + f"{card['value']:.6f}" + '</strong><div class="chart-note">' + escape(card['detail']) + '</div></div>'
        for card in payload['score_summary'])
    if not score_html:
        score_html = '<div class="card">当前最佳分数：等待首次有效评测</div>'
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    project_id = escape(str(payload.get("project", {}).get("project_id", "local")))
    release = __version__
    run_version = re.search(r"(?:^|-)v(0\.\d+)(?:-|$)", project_id)
    run_label = f"实验 v{run_version.group(1)} · 程序 v{release}" if run_version else f"程序 v{release}"
    brand = escape(f"GraphEvolve v{release} · {run_label}")
    document_title = escape(f"GraphEvolve · {run_label} · {project_id}")
    session_status = str(payload.get('session', {}).get('status', 'unknown'))
    if payload.get('stream_progress'):
        session_status = 'active' if payload['stream_progress']['status'] == 'running' else payload['stream_progress']['status']
    status_label = {'completed': '已结束', 'interrupted': '已中断', 'active': '运行中',
                    'paused': '已暂停'}.get(session_status, '状态未知')
    target_path.write_text(
        _HTML_TEMPLATE.replace("__BRAND__", brand)
        .replace("__PROJECT__", project_id)
        .replace("__DOCUMENT_TITLE__", document_title)
        .replace("__RUN_LABEL__", escape(status_label))
        .replace("__RUN_STATE__", escape(session_status, quote=True))
        .replace("__SCORE_SUMMARY__", score_html)
        .replace("__DATA__", data),
        encoding="utf-8",
    )
    return target_path


_HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__DOCUMENT_TITLE__</title>
<style>
:root { color-scheme: light; --bg:#f6f7f9; --panel:#ffffff; --line:#d9dee7; --text:#202631; --muted:#697386; --accent:#356ae6; --good:#2d8a63; --warn:#b7791f; --bad:#c4475a; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
header { padding:18px 24px 12px; border-bottom:1px solid var(--line); display:flex; gap:20px; align-items:center; flex-wrap:wrap; }
h1 { margin:0; font-size:22px; }
select, button { background:#fff; color:var(--text); border:1px solid #c8ced8; border-radius:5px; padding:7px 10px; }
button { cursor:pointer; }
.layout { display:grid; grid-template-columns:minmax(0,1fr) 340px; gap:14px; padding:14px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; min-width:0; }
.toolbar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
.toolbar span { color:var(--muted); }
.project-name { color:var(--muted); font-size:12px; max-width:420px; overflow-wrap:anywhere; }
.run-state { padding:5px 12px; border:1px solid var(--line); border-radius:5px; font-weight:700; }
.run-state[data-state="completed"] { color:var(--good); background:#edf7f1; }
.run-state[data-state="interrupted"] { color:var(--bad); background:#fff0f2; }
.run-state[data-state="active"] { color:var(--accent); background:#eef3ff; }
#runDetail { color:var(--muted); padding:0 24px 10px; }
#scoreSummary { margin:0 24px 10px; }
#deploymentSummary { margin:0 24px 12px; padding:12px 16px; background:#fff; border:1px solid var(--line); border-left:4px solid #b7791f; border-radius:6px; }
#deploymentSummary strong { display:block; overflow-wrap:anywhere; font-size:15px; }
#deploymentSummary .chart-note { margin:4px 0; }
.deployment-ring { fill:none; stroke:#b7791f; stroke-width:3px; pointer-events:none; }
.score-headline { display:block; font-size:28px; color:var(--accent); font-variant-numeric:tabular-nums; }
#canvas { width:100%; height:min(76vh,820px); min-height:650px; background:#fff; border-radius:6px; border:1px solid #d9dee7; touch-action:none; cursor:grab; }
#canvas:active { cursor:grabbing; }
.zoom-controls { display:inline-flex; gap:4px; margin-left:auto; }
.zoom-controls button { min-width:32px; padding:5px 8px; }
.hint { color:var(--muted); margin:5px 0 0; }
#details { overflow:auto; max-height:570px; color:var(--text); }
#details h3 { margin:0 0 8px; font-size:16px; }
#details .detail-kind { color:var(--muted); font-size:12px; margin-bottom:8px; }
#details .detail-row { display:grid; grid-template-columns:112px minmax(0,1fr); gap:8px; padding:7px 0; border-bottom:1px solid #edf0f4; align-items:start; }
#details .detail-label { color:var(--muted); font-size:12px; }
#details .detail-value { white-space:pre-wrap; overflow-wrap:anywhere; color:var(--text); }
#details .detail-value.metric { color:var(--good); font-weight:700; }
#details .detail-list { margin:0; padding-left:18px; }
#details .detail-object { display:grid; gap:4px; }
#details .raw-details { margin-top:12px; border-top:1px solid var(--line); padding-top:8px; }
#details .raw-details summary { cursor:pointer; color:var(--muted); font-size:12px; }
#details pre { margin:7px 0 0; white-space:pre-wrap; overflow-wrap:anywhere; font:11px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; }
.metric { font-size:20px; color:var(--good); margin:4px 0 10px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:8px; margin-top:10px; }
.chart-panel { margin-top:10px; border:1px solid var(--line); border-radius:8px; padding:10px; background:#fff; }
.chart-panel h3 { margin:0 0 4px; font-size:15px; }
.chart-note { color:var(--muted); font-size:12px; margin-bottom:6px; }
#scoreChart svg { width:100%; height:250px; display:block; }
.score-grid { stroke:#edf0f4; stroke-width:1; }
.score-axis { stroke:#aeb7c5; stroke-width:1; }
.score-line { fill:none; stroke:var(--accent); stroke-width:2.5; }
.score-dot { fill:#fff; stroke:var(--accent); stroke-width:2; cursor:pointer; }
.score-dot.selected { fill:var(--warn); stroke:var(--warn); stroke-width:3; }
.score-label { fill:var(--muted); font-size:10px; text-anchor:middle; }
.score-value { fill:var(--text); font-size:10px; text-anchor:middle; }
.score-y-label { fill:var(--muted); font-size:10px; text-anchor:end; }
.candidate-summary { margin-top:8px; color:var(--muted); font-size:12px; }
.candidate-table-wrap { overflow:auto; }
.candidate-table { width:100%; border-collapse:collapse; font-size:12px; }
.candidate-table th, .candidate-table td { text-align:left; padding:6px 7px; border-bottom:1px solid #edf0f4; vertical-align:top; }
.candidate-table th { color:var(--muted); font-weight:600; white-space:nowrap; }
.candidate-table .candidate-selected { background:#fff8e7; }
.candidate-table .candidate-history { color:#596579; }
.candidate-table .candidate-status { white-space:nowrap; }
.candidate-table .candidate-title { min-width:220px; overflow-wrap:anywhere; }
.candidate-table .priority { font-variant-numeric:tabular-nums; white-space:nowrap; }
.card { border:1px solid var(--line); border-radius:6px; padding:9px; background:#fff; }
.card b { color:var(--accent); }
.event { border-left:3px solid var(--accent); padding:6px 9px; margin-top:7px; background:#f8fafc; border-radius:4px; }
.event.good { border-left-color:var(--good); }
.event.bad { border-left-color:var(--bad); }
svg text { font-family:inherit; }
.edge { stroke:#9aa5b5; stroke-width:1.6; opacity:.88; marker-end:url(#arrow); pointer-events:none; }
.edge-hit { stroke:transparent; stroke-width:14; fill:none; cursor:pointer; pointer-events:stroke; }
.edge-group.selected .edge { stroke:#b7791f; stroke-width:3; opacity:1; }
.edge-group.selected .edge-label { fill:#8b5e13; font-weight:700; }
.edge.lineage, .edge.follows { stroke:#3d9a70; }
.edge.evidence, .edge.same_family { stroke:#8b6fc4; stroke-dasharray:6 4; }
.edge.shared_factor, .edge.related { stroke:#c58a2b; stroke-dasharray:3 4; }
.edge-label { fill:#4b5565; font-size:9px; pointer-events:none; paint-order:stroke; stroke:#fff; stroke-width:3px; stroke-linejoin:round; text-anchor:middle; }
.edge.related { stroke:#8b6fc4; stroke-dasharray:5 4; }
.edge.candidate { stroke:#356ae6; stroke-dasharray:3 4; }
.edge.execution { stroke:#3d9a70; }
.node { cursor:grab; stroke-width:2; }
.node:active { cursor:grabbing; }
.node.proposal { stroke:#356ae6; }
.node.outcome { stroke:#3d9a70; }
.node.origin { stroke-dasharray:4 2; }
.node.failed { stroke:#c4475a; }
.node.selected { stroke:#b7791f; stroke-width:4; }
.node-text { fill:#202631; font-size:11px; pointer-events:none; text-anchor:middle; }
.node-round { fill:#4b5565; font-size:8px; pointer-events:none; text-anchor:middle; }
@media(max-width:900px){ .layout{grid-template-columns:1fr;} #details{max-height:none;} }
</style>
</head>
<body>
<header><h1>__BRAND__</h1><span class="project-name">__PROJECT__</span><strong id="runState" class="run-state" data-state="__RUN_STATE__" role="status">__RUN_LABEL__</strong><label>轮次 <select id="iteration"></select></label><button id="methodBtn">方法图</button><button id="memoryBtn">经验图</button><button id="allBtn">全部</button><span id="status"></span></header>
<section id="scoreSummary" class="cards" aria-label="当前分数总览">__SCORE_SUMMARY__</section>
<section id="deploymentSummary" aria-label="当前实际部署方案"></section>
<div id="runDetail"></div>
<div class="layout"><main class="panel"><div class="toolbar"><span id="viewName">方法图</span><span>左键点击选择；按住左键拖动节点；空白处拖动画布；滚轮缩放。</span><span id="relationHint"></span><span class="zoom-controls"><button id="zoomOut" title="缩小">−</button><button id="zoomIn" title="放大">＋</button><button id="resetView">重置视图</button></span></div><svg id="canvas" viewBox="0 0 1200 700" preserveAspectRatio="xMidYMid meet"></svg><section id="scoreChart" class="chart-panel"></section><section id="actionPanel" class="chart-panel"></section><section id="candidatePanel" class="chart-panel"></section><div id="summary" class="cards"></div></main><aside class="panel"><h2>节点或边详情</h2><div id="details">选择一个节点或有向边</div></aside></div>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
let latestSession = DATA.session || {};
let latestBudget = DATA.budget || {};
let latestStream = DATA.stream_progress || null;
const projectBase = location.pathname.includes('/sessions/') ? '../../' : './';
const historyNotice = document.createElement('div');
if(latestStream && DATA.event_scope==='session'){
  const link=document.createElement('a');link.href=projectBase+'dashboard.html';
  link.textContent='当前图仅展示此历史检查点；点击查看全部检查点和当前部署的实时看板';
  historyNotice.appendChild(link);historyNotice.style.padding='10px 24px';
  document.querySelector('header').after(historyNotice);
}
function deployedId(){return String(latestStream?.deployment?.recipe_variant_id || '');}
function renderDeployment(){
  const box=$('deploymentSummary');box.replaceChildren();
  const deployment=latestStream?.deployment || {}, id=deployedId();
  const node=(DATA.method_graph?.nodes||[]).find(n=>nodeIds(n).includes(id));
  const heading=document.createElement('div');heading.textContent='当前实际部署 · 用于逐日预测';box.appendChild(heading);
  const saved=DATA.deployment_summary?.recipe_variant_id===id?DATA.deployment_summary?.title:'';
  const name=document.createElement('strong');name.textContent=id?(node?.title || saved || id):'尚未部署，正在研究首个有效方案';box.appendChild(name);
  if(id){
    const detail=document.createElement('div');detail.className='chart-note';
    detail.textContent=`版本 ${id.slice(0,8)} · 模型训练截止 ${deployment.fitted_through || '未知'} · 拟合实例 ${(deployment.deployment_id||'').slice(0,8)}。节点中的 adopted 表示曾被采用；当前部署以此处为准。`;
    box.appendChild(detail);
    const button=document.createElement('button');button.textContent='在方法图定位当前方案';button.onclick=focusDeployment;box.appendChild(button);
  }
  document.querySelectorAll('.deployment-ring').forEach(r=>r.style.display=r.dataset.recipe===id?'':'none');
}
function focusDeployment(){
  const node=(method.nodes||[]).find(n=>nodeIds(n).includes(deployedId()));
  if(!node)return;
  view='method';round='all';$('iteration').value='all';showDetails(node);
  const p=activePositions?.get(nodeId(node));
  if(p && activeTransform){activeTransform.x=VIEW_WIDTH/2-p.x*activeTransform.scale;activeTransform.y=VIEW_HEIGHT/2-p.y*activeTransform.scale;applyTransform();}
}
function renderScoreSummary(){
  const cards=(DATA.score_summary||[]).map(card=>({...card})), aggregate=latestStream?.aggregate;
  if(aggregate){
    for(const [key,field,label,detail] of [
      ['stream_rank_ic','rank_ic','全时间流 RankIC',`已结算 ${aggregate.scored_dates||0} 个预测日`],
      ['stream_rank_icir','rank_icir','全时间流 RankICIR','逐日 RankIC 均值 / 样本标准差（未年化）']]){
      if(aggregate[field]==null)continue;
      const value=cards.find(card=>card.key===key);
      if(value)Object.assign(value,{value:aggregate[field],detail});
      else cards.unshift({key,label,value:aggregate[field],detail});
    }
  }
  if(!cards.length)return;
  const box=$('scoreSummary');box.replaceChildren();
  for(const card of cards){const row=document.createElement('div');row.className='card';
    const label=document.createElement('div');label.textContent=card.label;
    const value=document.createElement('strong');value.className='score-headline';value.textContent=Number(card.value).toFixed(6);
    const detail=document.createElement('div');detail.className='chart-note';detail.textContent=card.detail;
    row.append(label,value,detail);box.appendChild(row);
  }
}
function renderRunStatus(apiState=null, live=false){
  renderScoreSummary();
  renderDeployment();
  const s=latestSession, state=latestStream ? (latestStream.status==='running'?'active':latestStream.status) : (s.status || 'unknown');
  const labels={completed:'已结束',interrupted:'已中断',active:'运行中',paused:'已暂停'};
  let title=labels[state] || '状态未知';
  if(latestStream && state==='active')title=s.status==='active'?'研究中':'逐日预测 / 等待反馈';
  if(state==='active' && apiState?.state==='waiting_for_service')title='等待 API 恢复';
  if(state==='active' && apiState?.state==='waiting_for_balance')title='等待 API 余额恢复';
  $('runState').textContent=title; $('runState').dataset.state=state;
  const events=DATA.events || [];
  const stop=[...events].reverse().find(e=>['budget_stop','research_stop'].includes(e.kind));
  const budget=latestBudget, tokens=budget.tokens || {};
  const independent=budget.token_equivalent_used_for_stopping===false;
  const spent=Number(budget.local_seconds || 0)+(independent?0:Number(tokens.equivalent_seconds || 0));
  const researchSpent=budget.budget_scope==='research_local_activity'
    ? Number(budget.research_local_seconds || 0) : spent;
  const reasons={budget_exhausted:'研究预算已用完',researcher_stop:'Agent 决定结束',
    iteration_limit:'达到轮次上限',finalization_reserve:'预算进入收尾阶段',
    experiment_does_not_fit:'剩余预算不足以执行下一项实验'};
  let reason=reasons[budget.stop_reason] || budget.stop_reason || '';
  if(latestStream && state==='active' && budget.research_budget_exhausted){
    title='研究额度不足 · 继续逐日预测';
    $('runState').textContent=title;
    reason='保留已拟合模型完成剩余时间流；当前未进行新的研究调用';
  }
  if(state==='completed' && !reason){
    if(budget.research_budget_exhausted || (budget.limit_seconds && researchSpent>=budget.limit_seconds) || stop?.kind==='budget_stop')reason='研究预算已用完';
    else reason=stop?.payload?.reason || '研究流程已结束';
  }
  const stamp=state==='completed' || state==='interrupted' ? '结束记录时间' : '最近记录时间';
  const when=s.updated_at ? new Date(s.updated_at).toLocaleString() : '未知';
  const streamInfo=latestStream ? `市场日期 ${latestStream.market_date} · 已预测 ${latestStream.predicted_dates} 日 · 已结算 ${latestStream.scored_dates} 日 · 下次审视 ${latestStream.next_review_date || '反馈触发 / 无预约'}` : '';
  $('runDetail').textContent=[streamInfo,reason,`${stamp} ${when}`,live?'已同步会话状态':'页面导出时的状态'].filter(Boolean).join(' · ');
  const deployedNode=(DATA.method_graph?.nodes||[]).find(n=>nodeIds(n).includes(deployedId()));
  const deployedTitle=deployedNode?.title || DATA.deployment_summary?.title || deployedId().slice(0,8);
  $('status').textContent=deployedId()?`当前采用：${deployedTitle}`:'尚未采用方案';
}
async function syncRunStatus(){
  if(!/^https?:$/.test(location.protocol))return;
  try{
    if(latestStream){
      const progressPath=location.pathname.includes('/sessions/')?'../../stream_progress.json':'stream_progress.json';
      const progress=await fetch(progressPath,{cache:'no-store'});
      if(progress.ok)latestStream=await progress.json();
      renderRunStatus();
    }
    const sessionPath=DATA.event_scope==='project'
      ? projectBase+'sessions/'+encodeURIComponent(DATA.session.session_id)+'/session.json' : 'session.json';
    const response=await fetch(sessionPath,{cache:'no-store'});
    if(!response.ok)return;
    const session=await response.json();
    if(session.session_id!==DATA.session?.session_id)return;
    latestSession=session;
    const [budget,api]=await Promise.all([projectBase+'budget.json',projectBase+'api_status.json'].map(async path=>{
      try{const r=await fetch(path,{cache:'no-store'});return r.ok?await r.json():null;}catch(_){return null;}
    }));
    if(budget)latestBudget=budget;
    renderRunStatus(api,true);
  }catch(_){renderRunStatus();$('runDetail').textContent+=' · 状态同步不可用';}
}
let view = 'method', round = 'all';
const positionStore = new Map();
const transformStore = new Map();
const VIEW_WIDTH = 1200, VIEW_HEIGHT = 700;
const WORLD_WIDTH = 1800, WORLD_HEIGHT = 1100;
let activePositions = null, activeGraphKey = '', activeTransform = null;
let dragging = null, panDragging = null, suppressNextClick = false;
let selectedNodeId = null, selectedEdgeKey = null;
// Layout v2 deliberately ignores coordinates saved by the old fixed 1000×570 canvas.
const positionStoragePrefix = `graphevolve-pos-v2|${String(DATA.project?.project_id || '')}|${String(DATA.session?.session_id || '')}`;
const method = DATA.method_graph || {nodes:[], edges:[]};
const memory = DATA.memory_graph || {nodes:[], edges:[]};
function label(n){ const text=String(n.title || n.conclusion || n.method_family || n.card_id || n.variant_id || n.node_id || '');return text.length>18?text.slice(0,18)+'…':text; }
function nodeIds(n){ return [n.card_id,n.id,n.node_id,n.variant_id].filter(x=>x!=null).map(String); }
function nodeId(n){ return nodeIds(n)[0]; }
function groupKey(n){ return String(n.method_family || n.method?.family || n.mutation_class || n.relation || 'other'); }
// Node colors are recomputed for the currently visible round.  They encode a
// cheap distance projection, not a stored graph relation: method metadata is
// tokenized, pairwise weighted-Jaccard distances are measured, and distances
// to three deterministic landmark nodes become R/G/B channels.  This keeps
// colors stable within a view while allowing a newly completed round to update
// the whole visible graph without changing any graph edge or node metadata.
let activeNodeColors = new Map(), activeColorKey = '';
function colorTokens(n){
  const values=new Map();
  const add=(value,weight=1)=>{
    if(value==null)return;
    const text=String(value).toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ');
    text.split(/\s+/).filter(Boolean).forEach(token=>values.set(token,(values.get(token)||0)+weight));
  };
  add(n.method_family || n.method?.family,3);
  add(n.mutation_class,2); add(n.relation,1);
  const factors=n.changed_factors || n.method?.changed_factors || [];
  (Array.isArray(factors)?factors:[factors]).forEach(value=>add(value,2));
  const components=n.method_components || n.method?.components || {};
  Object.entries(components||{}).forEach(([key,value])=>{add(key,1);add(value,2);});
  return values;
}
function colorDistance(a,b){
  const left=colorTokens(a), right=colorTokens(b);
  let intersection=0, union=0;
  new Set([...left.keys(),...right.keys()]).forEach(token=>{
    const l=left.get(token)||0, r=right.get(token)||0;
    intersection+=Math.min(l,r); union+=Math.max(l,r);
  });
  return union?1-intersection/union:1;
}
function normalizeColorChannel(values){
  const low=Math.min(...values), high=Math.max(...values);
  if(high-low<1e-9)return values.map(()=>0.72);
  return values.map(value=>0.38+0.62*(value-low)/(high-low));
}
function computeNodeColors(nodes,key){
  if(activeColorKey===key)return;
  activeColorKey=key; activeNodeColors=new Map();
  if(!nodes.length)return;
  const ordered=[...nodes].sort((a,b)=>nodeId(a).localeCompare(nodeId(b)));
  const anchorCount=Math.min(3,ordered.length), anchors=[ordered[0]];
  while(anchors.length<anchorCount){
    let best=null,bestDistance=-1;
    ordered.forEach(candidate=>{
      if(anchors.includes(candidate))return;
      const distance=Math.min(...anchors.map(anchor=>colorDistance(candidate,anchor)));
      if(distance>bestDistance || (Math.abs(distance-bestDistance)<1e-9 && nodeId(candidate)<nodeId(best))){best=candidate;bestDistance=distance;}
    });
    if(best)anchors.push(best);else break;
  }
  const channels=nodes.map(node=>anchors.map(anchor=>1-colorDistance(node,anchor)));
  const normalized=[0,1,2].map(channel=>normalizeColorChannel(channels.map(row=>row[channel] ?? 0.72)));
  nodes.forEach((node,index)=>{
    const rgb=normalized.map(channel=>Math.round(255*channel[index]));
    activeNodeColors.set(nodeId(node),`rgb(${rgb[0]} ${rgb[1]} ${rgb[2]})`);
  });
}
function nodeColor(n){return activeNodeColors.get(nodeId(n)) || 'rgb(210 220 235)';}
function renderActionPanel(){
  const box=$('actionPanel'); box.replaceChildren();
  const events=DATA.events || [];
  const actions=events.filter(e=>e.kind==='research_action_started');
  if(!actions.length){box.hidden=true;return;} box.hidden=false;
  const heading=document.createElement('h3');heading.textContent=DATA.event_scope==='project'?'全部检查点的研究动作':'当前检查点的研究动作';box.appendChild(heading);
  const names={query:'查询',probe:'短试',experiment:'完整评测',evaluate:'冻结版本评测',compare:'版本比较',adjust:'调整策略',stop:'结束本检查点'};
  const done=new Map(events.filter(e=>e.kind==='research_action_finished').map(e=>[e.payload.action_id,e.payload]));
  const counts={};for(const e of actions)counts[e.payload.action]=(counts[e.payload.action]||0)+1;
  const summary=document.createElement('p');summary.className='chart-note';
  summary.textContent=Object.entries(counts).map(([key,value])=>`${names[key]||key} ${value}`).join(' · ');box.appendChild(summary);
  const selector=document.createElement('select');selector.setAttribute('aria-label','研究检查点');
  selector.add(new Option(`全部检查点（${actions.length} 个动作）`,'all'));
  for(const stage of DATA.research_stages||[]){const date=stage.evaluation_context?.available_at||'';selector.add(new Option(`检查点 ${stage.index} · ${date}`,String(stage.index)));}
  box.appendChild(selector);const list=document.createElement('div');box.appendChild(list);
  function showActions(){list.replaceChildren();
  const shown=selector.value==='all'?actions:actions.filter(event=>String(event.stage_index)===selector.value);
  for(const event of shown){
    const p=event.payload, result=done.get(p.action_id), row=document.createElement('div');row.className='event';
    const stage=event.stage_index?`检查点 ${event.stage_index} · `:'';
    const button=document.createElement('button');button.textContent=`${stage}动作 ${p.action_index||'?'} · ${names[p.action]||p.action} · ${result ? (result.status==='error'?'需调整':'已完成'):'执行中'}`;
    button.onclick=()=>renderDetails('研究动作',names[p.action]||p.action,{...p,...result});row.appendChild(button);
    const detail=document.createElement('div');detail.textContent=p.reason||'';row.appendChild(detail);list.appendChild(row);
  }}
  selector.onchange=showActions;showActions();
}
function restorePositions(key, positions){
  try{
    const saved=JSON.parse(localStorage.getItem(positionStoragePrefix+'|'+key) || '{}');
    positions.forEach((_, id)=>{ const p=saved[id]; if(p && Number.isFinite(p.x) && Number.isFinite(p.y)) positions.set(id,{x:p.x,y:p.y}); });
  }catch(_){ }
  return positions;
}
function persistPositions(){
  if(!activePositions || !activeGraphKey)return;
  try{ localStorage.setItem(positionStoragePrefix+'|'+activeGraphKey, JSON.stringify(Object.fromEntries(activePositions))); }catch(_){ }
}
function restoreTransform(key, positions){
  try{
    const raw=JSON.parse(localStorage.getItem(positionStoragePrefix+'|transform|'+key) || 'null');
    if(raw && Number.isFinite(raw.x) && Number.isFinite(raw.y) && Number.isFinite(raw.scale) && raw.scale>0){
      return {x:raw.x,y:raw.y,scale:raw.scale};
    }
  }catch(_){ }
  if(!positions || !positions.size)return {x:0,y:0,scale:0.8};
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  positions.forEach(p=>{minX=Math.min(minX,p.x);minY=Math.min(minY,p.y);maxX=Math.max(maxX,p.x);maxY=Math.max(maxY,p.y);});
  const width=Math.max(1,maxX-minX+150), height=Math.max(1,maxY-minY+150);
  const scale=Math.max(0.42,Math.min(1,(VIEW_WIDTH-70)/width,(VIEW_HEIGHT-70)/height));
  return {x:(VIEW_WIDTH-(minX+maxX)*scale)/2,y:(VIEW_HEIGHT-(minY+maxY)*scale)/2,scale};
}
function persistTransform(){
  if(!activeGraphKey || !activeTransform)return;
  try{ localStorage.setItem(positionStoragePrefix+'|transform|'+activeGraphKey, JSON.stringify(activeTransform)); }catch(_){ }
}
function applyTransform(){
  const layer=$('graphLayer');
  if(layer && activeTransform)layer.setAttribute('transform',`translate(${activeTransform.x} ${activeTransform.y}) scale(${activeTransform.scale})`);
}
function edgeLabel(e){
  const base=String(e.relation||e.edge_type||e.label||'relation').replaceAll('_',' ');
  const targetChange=e.target_change||{};
  if(view==='memory' && targetChange.iteration!=null) return `${base} · 第${targetChange.iteration}轮`;
  return base;
}
function edgeKey(e){ return `${String(e.source)}→${String(e.target)}|${String(e.edge_type||e.relation||'')}`; }
function findNode(id){ const wanted=String(id); return (view==='memory'?memory:method).nodes.find(n=>nodeIds(n).includes(wanted)); }
function changeOf(n){
  if(!n) return {};
  return n.change || n.change_request || {
    iteration:n.iteration, title:n.title, mutation_class:n.mutation_class,
    change_logic:n.change_logic, changed_factors:n.changed_factors,
    method_components:n.method_components, question:n.question,
  };
}
function visibleGraph(){
  const g = view === 'memory' ? memory : method;
  let nodes = (g.nodes || []).filter(n => n.node_type !== 'root' && n.variant_id !== '__project_root__' && n.id !== '__project_root__' && n.node_id !== '__project_root__');
  nodes = nodes.filter(n => round === 'all' || (Number(n.iteration) || 0) <= Number(round));
  if (round !== 'all' && !nodes.length) nodes = (g.nodes || []).filter(n => n.node_type !== 'root' && n.variant_id !== '__project_root__' && n.id !== '__project_root__' && n.node_id !== '__project_root__');
  const ids = new Set(nodes.flatMap(nodeIds));
  let edges = (g.edges || []).filter(e => ids.has(String(e.source)) && ids.has(String(e.target)));
  return {nodes, edges};
}
function metricSeries(){
  if(DATA.research_metric_series)return DATA.research_metric_series;
  const byRound=new Map();
  (DATA.events||[]).forEach(event=>{
    if(event.kind!=='iteration_finished')return;
    const payload=event.payload||{}, iteration=Number(payload.iteration), metric=Number(payload.metric);
    if(payload.metric==null || payload.metric==='' || !Number.isFinite(iteration) || !Number.isFinite(metric) || payload.completed_research===false)return;
    const key=`${event.stage_index||''}:${iteration}`;
    byRound.set(key,{iteration,stage_index:event.stage_index,metric,decision:payload.decision||'',variant_id:payload.variant_id||''});
  });
  return [...byRound.values()].sort((a,b)=>(a.stage_index||0)-(b.stage_index||0)||a.iteration-b.iteration);
}
function prioritySeries(){
  const items=(DATA.artifacts||[]).filter(item=>item.kind==='candidate_priorities' && item.payload?.ranked);
  items.sort((a,b)=>String(a.created_at||'').localeCompare(String(b.created_at||'')));
  return items.map((item,index)=>({
    iteration:Number(item.payload.iteration)||index+1,
    parent_variant_id:item.payload.parent_variant_id||'',
    ranked:item.payload.ranked||[],
  }));
}
function svgNode(name, attrs={}){
  const node=document.createElementNS('http://www.w3.org/2000/svg',name);
  Object.entries(attrs).forEach(([key,value])=>node.setAttribute(key,String(value)));
  return node;
}
function formatMetric(value){
  return Number(value).toLocaleString(undefined,{maximumFractionDigits:6});
}
function renderScoreChart(){
  const box=$('scoreChart'); box.replaceChildren();
  const series=metricSeries();
  const heading=document.createElement('h3'); heading.textContent=latestStream?'研究评测结果 · 按窗口分段':'每轮主指标变化'; box.appendChild(heading);
  if(!series.length){
    const empty=document.createElement('div'); empty.className='chart-note'; empty.textContent='暂无已完成研究轮次的独立评测指标'; box.appendChild(empty); return;
  }
  const values=series.map(item=>item.metric), minValue=Math.min(...values), maxValue=Math.max(...values);
  const span=Math.max(maxValue-minValue,Math.abs(maxValue)*0.04,0.000001), low=minValue-span*0.12, high=maxValue+span*0.12;
  const width=960, height=240, left=62, right=24, top=24, bottom=42, plotWidth=width-left-right, plotHeight=height-top-bottom;
  const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':'每轮主指标折线图'});
  for(let index=0;index<=4;index++){
    const value=high-(high-low)*index/4, y=top+plotHeight*index/4;
    svg.appendChild(svgNode('line',{x1:left,y1:y,x2:width-right,y2:y,class:'score-grid'}));
    const text=svgNode('text',{x:left-8,y:y+3,class:'score-y-label'}); text.textContent=formatMetric(value); svg.appendChild(text);
  }
  svg.appendChild(svgNode('line',{x1:left,y1:top+plotHeight,x2:width-right,y2:top+plotHeight,class:'score-axis'}));
  const points=series.map((item,index)=>{
    const x=left+plotWidth*(series.length===1?0.5:index/(series.length-1));
    const y=top+plotHeight*(high-item.metric)/(high-low);
    return {item,x,y};
  });
  const windows=new Map();
  points.forEach(point=>{const key=point.item.comparison_key||'';if(!windows.has(key))windows.set(key,[]);windows.get(key).push(point);});
  windows.forEach(group=>{if(group.length>1)svg.appendChild(svgNode('polyline',{
    points:group.map(point=>`${point.x},${point.y}`).join(' '),class:'score-line'}));});
  points.forEach(({item,x,y})=>{
    const context=item.evaluation_context||{}, period=context.evaluation_start?`${context.evaluation_start} 至 ${context.evaluation_end}`:'原记录未提供评测窗口';
    const dot=svgNode('circle',{cx:x,cy:y,r:4,class:`score-dot${round===String(item.iteration)?' selected':''}`});
    if(item.measurement_kind==='原码复测')dot.style.fill='#b7791f';
    const title=svgNode('title'); title.textContent=`${item.stage_index?'检查点'+item.stage_index+' · ':''}第${item.iteration}轮 · ${item.measurement_kind||'实验'} · ${formatMetric(item.metric)} · ${item.decision||'完成'}\n评测：${period}\n训练截止：${context.train_end||'未知'}\n版本：${item.variant_id||'未知'}`; dot.appendChild(title); svg.appendChild(dot);
    dot.style.cursor='pointer';dot.onclick=()=>{const node=method.nodes.find(n=>nodeIds(n).includes(item.variant_id));if(node)showDetails(node);};
    const value=svgNode('text',{x,y:y-10,class:'score-value'}); value.textContent=formatMetric(item.metric); svg.appendChild(value);
    const label=svgNode('text',{x,y:height-22,class:'score-label'});label.textContent=item.stage_index?'检查点'+item.stage_index:'研究';svg.appendChild(label);
    const step=svgNode('text',{x,y:height-7,class:'score-label'});step.textContent=item.measurement_kind==='原码复测'?'复测 '+item.variant_id.slice(0,4):'第'+item.iteration+'轮';svg.appendChild(step);
  });
  box.appendChild(svg);
  const note=document.createElement('div'); note.className='chart-note';
  const retests=series.filter(item=>item.measurement_kind==='原码复测').length;
  note.textContent=`${series.length} 次有效评测（含 ${retests} 次原码复测），${windows.size} 组评测条件。只连接同检查点、同评测条件的结果；跨窗口不连线。金色实心点表示原码复测。悬停查看窗口，点击查看版本详情。`;
  box.appendChild(note);
  if(latestStream){
    const details=document.createElement('details'), summary=document.createElement('summary');summary.textContent='查看各检查点的训练与评测窗口';details.appendChild(summary);
    windows.forEach(group=>{const item=group[0].item, c=item.evaluation_context||{};
      const line=document.createElement('div');line.className='chart-note';
      line.textContent=`检查点 ${item.stage_index||'?'}：训练截止 ${c.train_end||'未知'}，评测 ${c.evaluation_start||'?'} 至 ${c.evaluation_end||'?'} · ${group.length} 次评测`;
      details.appendChild(line);
    });box.appendChild(details);
  }
}
function renderCandidatePanel(){
  const box=$('candidatePanel'); box.replaceChildren();
  const decisions=DATA.decision_candidates||[];
  if(decisions.length){renderDecisionCandidates(box,decisions);return;}
  const heading=document.createElement('h3'); heading.textContent='每轮候选方法排序'; box.appendChild(heading);
  const all=prioritySeries();
  let selected=round==='all'?all.at(-1):all.filter(item=>String(item.iteration)===String(round)).at(-1);
  if(!selected && round!=='all')selected=all.at(-1);
  if(!selected){
    const empty=document.createElement('div'); empty.className='chart-note'; empty.textContent='暂无候选排序记录'; box.appendChild(empty); return;
  }
  const rows=selected.ranked, methodNodes=method.nodes||[];
  const source=document.createElement('div'); source.className='candidate-summary';
  const newCount=rows.filter(row=>{const node=methodNodes.find(item=>nodeIds(item).includes(String(row.candidate?.variant_id))); return node && Number(node.iteration)===Number(selected.iteration);}).length;
  const oldCount=rows.length-newCount;
  source.textContent=`第${selected.iteration}轮存档排序 ${rows.length} 个候选：本轮新增 ${newCount} 个，历史候选/回溯分支 ${oldCount} 个。${round==='all'?'（当前显示最近一轮；选择轮次可查看对应批次）':''}`;
  box.appendChild(source);
  const wrap=document.createElement('div'); wrap.className='candidate-table-wrap';
  const table=document.createElement('table'); table.className='candidate-table';
  const head=document.createElement('thead'); head.innerHTML='<tr><th>排序</th><th>候选方法</th><th>关系</th><th>优先级</th><th>状态</th></tr>'; table.appendChild(head);
  const body=document.createElement('tbody');
  const selectedVariant=metricSeries().find(item=>item.iteration===selected.iteration)?.variant_id;
  rows.forEach((row,index)=>{
    const candidate=row.candidate||{}, node=methodNodes.find(item=>nodeIds(item).includes(String(candidate.variant_id))), originalIteration=node?.iteration;
    const tr=document.createElement('tr');
    if(String(candidate.variant_id)===String(selectedVariant))tr.className='candidate-selected';
    const rank=document.createElement('td'); rank.textContent=String(index+1); tr.appendChild(rank);
    const title=document.createElement('td'); title.className='candidate-title'; title.textContent=String(candidate.title||node?.title||candidate.method?.family||'未命名方法');
    if(originalIteration!=null && Number(originalIteration)!==Number(selected.iteration))title.classList.add('candidate-history'); tr.appendChild(title);
    const relation=document.createElement('td'); relation.textContent=String(candidate.relation||''); tr.appendChild(relation);
    const priority=document.createElement('td'); priority.className='priority'; priority.textContent=Number.isFinite(Number(row.priority))?Number(row.priority).toFixed(4):'不可用'; tr.appendChild(priority);
    const status=document.createElement('td'); status.className='candidate-status'; status.textContent=row.graph_signal?.feasible===false?'预算不可行':(String(candidate.variant_id)===String(selectedVariant)?'本轮已执行':(originalIteration!=null && Number(originalIteration)!==Number(selected.iteration)?'历史候选':'待选')); tr.appendChild(status);
    body.appendChild(tr);
  });
  table.appendChild(body); wrap.appendChild(table); box.appendChild(wrap);
}
function renderDecisionCandidates(box,decisions){
  const heading=document.createElement('h3');heading.textContent='研究决策候选与选择';box.appendChild(heading);
  const selected=round==='all'?decisions.at(-1):decisions.filter(d=>String(d.iteration)===String(round)).at(-1);
  if(!selected){const empty=document.createElement('p');empty.textContent='该轮暂无研究决策候选记录';box.appendChild(empty);return;}
  const rows=selected.rows, oldCount=rows.filter(r=>r.source==='历史候选').length, newCount=rows.filter(r=>r.source==='本次新增').length;
  const summary=document.createElement('p');summary.className='chart-note';
  summary.textContent=`${selected.stage_index?'检查点'+selected.stage_index+' · ':''}第${selected.iteration}轮 · 动作${selected.action_index} · 收到历史候选 ${oldCount} 个，本次新增 ${newCount} 个，选择执行 ${rows.filter(r=>r.selected).length} 个。${selected.omitted?`另有 ${selected.omitted} 个摘要因上下文容量省略。`:''}列表按来源展示；历史优先级是系统建议，LLM 未返回完整排序。`;
  box.appendChild(summary);
  const table=document.createElement('table');table.className='candidate-table';
  const head=document.createElement('thead');head.innerHTML='<tr><th>来源</th><th>候选方法</th><th>关系</th><th>历史建议优先级</th><th>本次选择</th></tr>';table.appendChild(head);
  const body=document.createElement('tbody');
  rows.forEach(row=>{
    const c=row.candidate||{},tr=document.createElement('tr');if(row.selected)tr.className='candidate-selected';
    const values=[row.source,c.title||c.method?.family||row.candidate_id||'未命名方法',c.relation||'',row.priority!=null&&Number.isFinite(Number(row.priority))?Number(row.priority).toFixed(4):'—',row.selected?'已选定':'未选定'];
    values.forEach((value,index)=>{const td=document.createElement('td');td.textContent=value;if(index===1){td.className='candidate-title';td.title=String(value);}tr.appendChild(td);});
    tr.onclick=()=>renderDetails('研究候选',c.title||'候选',{...c,source:row.source,candidate_id:row.candidate_id,advisory_priority:row.priority,selected:row.selected});
    body.appendChild(tr);
  });
  table.appendChild(body);const wrap=document.createElement('div');wrap.className='candidate-table-wrap';wrap.appendChild(table);box.appendChild(wrap);
  const reason=document.createElement('p');reason.className='chart-note';reason.textContent=`选择理由：${selected.reason}`;box.appendChild(reason);
}
function layout(nodes, edges){
  const positions=new Map(), points=new Map(), groups=[...new Set(nodes.map(groupKey))];
  const cols=Math.max(1,Math.ceil(Math.sqrt(groups.length))), rows=Math.max(1,Math.ceil(groups.length/cols));
  const centers=new Map(); groups.forEach((g,i)=>{ const col=i%cols, row=Math.floor(i/cols); centers.set(g,{x:220+(col+0.5)*((WORLD_WIDTH-440)/cols),y:170+(row+0.5)*((WORLD_HEIGHT-340)/rows)}); });
  nodes.forEach((n,i)=>{ const c=centers.get(groupKey(n)); const angle=(i*2.399)-Math.PI/2; const radius=82+(i%5)*28; points.set(nodeId(n),{x:c.x+Math.cos(angle)*radius,y:c.y+Math.sin(angle)*radius}); });
  const lookup=new Map(); nodes.forEach(n=>nodeIds(n).forEach(id=>lookup.set(id,nodeId(n))));
  for(let step=0;step<140;step++){
    const force=new Map(nodes.map(n=>[nodeId(n),{x:0,y:0}]));
    for(let i=0;i<nodes.length;i++) for(let j=i+1;j<nodes.length;j++){
      const a=points.get(nodeId(nodes[i])), b=points.get(nodeId(nodes[j])); let dx=a.x-b.x, dy=a.y-b.y, d=Math.max(18,Math.hypot(dx,dy));
      const push=12000/(d*d), fx=push*dx/d, fy=push*dy/d; force.get(nodeId(nodes[i])).x+=fx; force.get(nodeId(nodes[i])).y+=fy; force.get(nodeId(nodes[j])).x-=fx; force.get(nodeId(nodes[j])).y-=fy;
    }
    edges.forEach(e=>{ const sa=lookup.get(String(e.source)), sb=lookup.get(String(e.target)); if(!sa||!sb||sa===sb)return; const a=points.get(sa),b=points.get(sb); let dx=b.x-a.x,dy=b.y-a.y,d=Math.max(1,Math.hypot(dx,dy)); const pull=(d-220)*0.009,fx=pull*dx/d,fy=pull*dy/d; force.get(sa).x+=fx;force.get(sa).y+=fy;force.get(sb).x-=fx;force.get(sb).y-=fy; });
    nodes.forEach(n=>{ const id=nodeId(n), p=points.get(id), c=centers.get(groupKey(n)), f=force.get(id); f.x+=(c.x-p.x)*0.035; f.y+=(c.y-p.y)*0.035; p.x=Math.max(90,Math.min(WORLD_WIDTH-90,p.x+f.x*0.55)); p.y=Math.max(90,Math.min(WORLD_HEIGHT-90,p.y+f.y*0.55)); });
  }
  // A deterministic overlap resolver guarantees a readable initial state even
  // when the force layout converges with two nodes in the same small pocket.
  const minimum=104;
  for(let pass=0;pass<90;pass++){
    let moved=false;
    for(let i=0;i<nodes.length;i++) for(let j=i+1;j<nodes.length;j++){
      const a=points.get(nodeId(nodes[i])), b=points.get(nodeId(nodes[j]));
      let dx=a.x-b.x,dy=a.y-b.y,d=Math.hypot(dx,dy);
      if(d>=minimum)continue;
      if(d<0.001){ const angle=((i*37+j*17)%360)*Math.PI/180; dx=Math.cos(angle);dy=Math.sin(angle);d=1; }
      const shift=(minimum-d)/2, sx=dx/d*shift, sy=dy/d*shift;
      a.x=Math.max(90,Math.min(WORLD_WIDTH-90,a.x+sx)); a.y=Math.max(90,Math.min(WORLD_HEIGHT-90,a.y+sy));
      b.x=Math.max(90,Math.min(WORLD_WIDTH-90,b.x-sx)); b.y=Math.max(90,Math.min(WORLD_HEIGHT-90,b.y-sy)); moved=true;
    }
    if(!moved)break;
  }
  nodes.forEach(n=>nodeIds(n).forEach(id=>positions.set(id,points.get(nodeId(n)))));
  return positions;
}
function svgPoint(event){
  const svg=$('canvas'), point=svg.createSVGPoint();
  point.x=event.clientX; point.y=event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}
function worldPoint(event){
  const point=svgPoint(event), transform=activeTransform||{x:0,y:0,scale:1};
  return {x:(point.x-transform.x)/transform.scale,y:(point.y-transform.y)/transform.scale};
}
function startDrag(event, node){
  if(event.button!=null && event.button!==0)return;
  event.stopPropagation();
  const ids=nodeIds(node), id=nodeId(node), point=worldPoint(event), old=activePositions.get(id);
  dragging={ids, id, node, startX:point.x, startY:point.y, offsetX:old.x-point.x, offsetY:old.y-point.y, pointerId:event.pointerId, captured:false};
  showDetails(node, false);
}
function moveDrag(event){
  if(!dragging || !activePositions)return;
  const point=worldPoint(event), p={x:point.x+dragging.offsetX,y:point.y+dragging.offsetY};
  if(!dragging.captured && Math.hypot(point.x-dragging.startX,point.y-dragging.startY)<=8)return;
  if(!dragging.captured){
    dragging.captured=true;
    try{$('canvas').setPointerCapture(dragging.pointerId);}catch(_){ }
  }
  p.x=Math.max(90,Math.min(WORLD_WIDTH-90,p.x)); p.y=Math.max(90,Math.min(WORLD_HEIGHT-90,p.y));
  const old=activePositions.get(dragging.id); if(Math.hypot(p.x-old.x,p.y-old.y)<1)return;
  dragging.ids.forEach(id=>activePositions.set(id,p)); persistPositions(); draw(true);
}
function startPan(event){
  if(event.button!=null && event.button!==0)return;
  if(event.target!==$('canvas'))return;
  event.preventDefault();
  const point=svgPoint(event);
  panDragging={startX:point.x,startY:point.y,x:activeTransform?.x||0,y:activeTransform?.y||0,pointerId:event.pointerId,moved:false,captured:false};
  try{$('canvas').setPointerCapture(event.pointerId);panDragging.captured=true;}catch(_){ }
}
function movePan(event){
  if(!panDragging || !activeTransform)return;
  const point=svgPoint(event), dx=point.x-panDragging.startX, dy=point.y-panDragging.startY;
  if(Math.hypot(dx,dy)>3)panDragging.moved=true;
  activeTransform.x=panDragging.x+dx; activeTransform.y=panDragging.y+dy;
  applyTransform(); persistTransform();
}
function endDrag(event){
  if(!dragging)return;
  const finished=dragging;
  if(finished.captured){try{$('canvas').releasePointerCapture(finished.pointerId);}catch(_){ }}
  dragging=null;
  suppressNextClick=true;
  if(!finished.captured && finished.node)showDetails(finished.node);
  setTimeout(()=>{suppressNextClick=false;},0);
}
function endPan(event){
  if(!panDragging)return;
  if(panDragging.captured){try{$('canvas').releasePointerCapture(panDragging.pointerId);}catch(_){ }}
  const moved=panDragging.moved;
  panDragging=null;
  if(moved)suppressNextClick=true;
  if(moved)setTimeout(()=>{suppressNextClick=false;},0);
}
function zoomAt(event,factor){
  if(!activeTransform)return;
  const before=svgPoint(event), oldScale=activeTransform.scale;
  const next=Math.max(0.35,Math.min(3.5,oldScale*factor));
  if(Math.abs(next-oldScale)<0.0001)return;
  const worldX=(before.x-activeTransform.x)/oldScale, worldY=(before.y-activeTransform.y)/oldScale;
  activeTransform.scale=next;
  activeTransform.x=before.x-worldX*next; activeTransform.y=before.y-worldY*next;
  applyTransform(); persistTransform();
}
function resetView(){
  // Explicit reset ignores the saved view and fits all current nodes.
  activeTransform=activePositions?.size?(()=>{
    let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
    activePositions.forEach(p=>{minX=Math.min(minX,p.x);minY=Math.min(minY,p.y);maxX=Math.max(maxX,p.x);maxY=Math.max(maxY,p.y);});
    const width=Math.max(1,maxX-minX+150),height=Math.max(1,maxY-minY+150);
    const scale=Math.max(0.42,Math.min(1,(VIEW_WIDTH-70)/width,(VIEW_HEIGHT-70)/height));
    return {x:(VIEW_WIDTH-(minX+maxX)*scale)/2,y:(VIEW_HEIGHT-(minY+maxY)*scale)/2,scale};
  })():{x:0,y:0,scale:0.8};
  transformStore.set(activeGraphKey,activeTransform);
  persistTransform(); applyTransform();
}
function draw(){
  const svg = $('canvas'); while(svg.firstChild) svg.removeChild(svg.firstChild);
  const g = visibleGraph(), nodes=g.nodes, edges=g.edges;
  $('viewName').textContent = view === 'memory' ? '经验图' : '方法图';
  $('relationHint').textContent = view === 'memory'
    ? '经验图：标签区分检查点内轮次、验证结果和前向反馈；起点只表示没有前序经验。颜色表示方法相似度。'
    : '方法图：候选设想 → 已执行版本不是两次实验；描边突出显示当前采用的方案。颜色表示方法相似度。';
  const graphKey=view+'|'+round;
  let positions=positionStore.get(graphKey);
  if(!positions){ positions=restorePositions(graphKey,layout(nodes, edges)); positionStore.set(graphKey,positions); }
  activeGraphKey=graphKey; activePositions=positions;
  if(!transformStore.has(graphKey))transformStore.set(graphKey,restoreTransform(graphKey,positions));
  activeTransform=transformStore.get(graphKey);
  computeNodeColors(nodes,graphKey);
  const lookup=new Map(); nodes.forEach(n=>nodeIds(n).forEach(id=>lookup.set(id,n)));
  const defs=document.createElementNS('http://www.w3.org/2000/svg','defs');
  defs.innerHTML='<marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L10,5 L0,10 Z" fill="#7b8798"/></marker>';
  svg.appendChild(defs);
  const layer=document.createElementNS('http://www.w3.org/2000/svg','g');
  layer.setAttribute('id','graphLayer');
  svg.appendChild(layer);
  edges.forEach((e,index)=>{
    const a=positions.get(String(e.source)),b=positions.get(String(e.target)); if(!a||!b)return;
    const dx=b.x-a.x, dy=b.y-a.y, distance=Math.max(1,Math.hypot(dx,dy)), radius=36;
    const x1=a.x+dx*radius/distance, y1=a.y+dy*radius/distance;
    const x2=b.x-dx*radius/distance, y2=b.y-dy*radius/distance;
    const group=document.createElementNS('http://www.w3.org/2000/svg','g');
    group.setAttribute('class','edge-group'+(selectedEdgeKey===edgeKey(e)?' selected':''));
    const hit=document.createElementNS('http://www.w3.org/2000/svg','line');
    hit.setAttribute('x1',x1); hit.setAttribute('y1',y1); hit.setAttribute('x2',x2); hit.setAttribute('y2',y2); hit.setAttribute('class','edge-hit');
    hit.onclick=event=>{event.stopPropagation();showEdgeDetails(e);};
    const line=document.createElementNS('http://www.w3.org/2000/svg','line');
    line.setAttribute('x1',x1); line.setAttribute('y1',y1); line.setAttribute('x2',x2); line.setAttribute('y2',y2); line.setAttribute('class','edge '+(e.edge_type||e.relation||''));
    const title=document.createElementNS('http://www.w3.org/2000/svg','title'); title.textContent=edgeLabel(e)+' · '+(e.reason||''); line.appendChild(title);
    const text=document.createElementNS('http://www.w3.org/2000/svg','text');
    const offset=((index%3)-1)*11;
    text.setAttribute('x',(x1+x2)/2+offset); text.setAttribute('y',(y1+y2)/2-5+offset); text.setAttribute('class','edge-label'); text.textContent=edgeLabel(e);
    group.appendChild(hit); group.appendChild(line); group.appendChild(text); layer.appendChild(group);
  });
  nodes.forEach(n=>{
    const p=positions.get(nodeId(n)); if(!p)return;
    const group=document.createElementNS('http://www.w3.org/2000/svg','g');
    const c=document.createElementNS('http://www.w3.org/2000/svg','circle');
    c.setAttribute('cx',p.x);c.setAttribute('cy',p.y);c.setAttribute('r',34);c.setAttribute('fill',nodeColor(n));
    c.setAttribute('class','node '+(n.node_type||'')+(n.origin?' origin':'')+(n.status==='failed'?' failed':'')+(selectedNodeId===nodeId(n)?' selected':''));
    group.onpointerdown=e=>startDrag(e,n);
    group.onclick=e=>{e.stopPropagation();if(!suppressNextClick)showDetails(n);};
    group.appendChild(c);
    if(view==='method' && n.node_type==='outcome'){
      const ring=svgNode('circle',{cx:p.x,cy:p.y,r:40,class:'deployment-ring','data-recipe':nodeId(n)});
      ring.style.display=nodeId(n)===deployedId()?'':'none';group.appendChild(ring);
    }
    const title=document.createElementNS('http://www.w3.org/2000/svg','title');
    title.textContent=`${n.display_round||''} · ${n.display_kind||''} · ${String(n.title||n.conclusion||n.method_family||'')}`;
    group.appendChild(title);
    const t=document.createElementNS('http://www.w3.org/2000/svg','text');t.setAttribute('x',p.x);t.setAttribute('y',p.y+4);t.setAttribute('class','node-text');t.textContent=label(n);group.appendChild(t);layer.appendChild(group);
    const r=svgNode('text',{x:p.x,y:p.y+20,class:'node-round'});
    const shortId=nodeId(n).startsWith('proposal-')?nodeId(n).slice(-6):nodeId(n).slice(0,6);
    r.textContent=view==='memory'?(n.display_round||''):`${n.display_kind||''} · ${shortId}`;group.appendChild(r);
    if(view==='memory'){const kind=svgNode('text',{x:p.x,y:p.y+33,class:'node-round'});kind.textContent=n.display_kind||'';group.appendChild(kind);}
  });
  applyTransform();
  const events=(DATA.events||[]).filter(e=>['iteration_finished','technical_attempt','research_stop'].includes(e.kind));
  const shown=round==='all'?events:events.filter(e=>String(e.payload?.iteration||'')===String(round));
  const eventHtml=shown.slice(-6).map(e=>{const p=e.payload||{}; const bad=e.kind==='technical_attempt'; return `<div class="event ${bad?'bad':'good'}"><b>${e.kind}</b> · 第${p.iteration||'?'}轮 · ${p.decision||p.reason||''}<br>指标：${p.metric==null?'未测得':p.metric} ${p.next_question?'<br>下一问题：'+p.next_question:''}</div>`;}).join('');
  const groups=[...new Set(nodes.map(groupKey))]; const legend=groups.map(g=>`<span>${g}</span>`).join(' · ');
  $('summary').innerHTML = `<div class="card"><b>节点</b><br>${nodes.length}</div><div class="card"><b>有向关系</b><br>${edges.length}</div><div class="card"><b>方法族</b><br>${groups.length}<br>${legend}</div>${eventHtml}`;
  renderScoreChart();
  renderActionPanel();
  renderCandidatePanel();
}
const FIELD_LABELS={
  display_kind:'节点含义', display_round:'所属检查点与轮次 / 反馈时间', display_period:'评价区间',
  is_current_deployment:'是否当前部署代码', evaluation_context:'本次测量条件',
  measurement_source_variant_id:'复测所用原代码版本', origin:'是否没有前序经验边',
  result_kind:'结果类型', action_id:'研究动作 ID', action_index:'动作序号', action:'动作', policy_version:'策略版本',
  result_id:'结果工件', resource_seconds:'复合预算消耗秒',
  id:'节点 ID', title:'标题', node_type:'节点类型', iteration:'研究轮次',
  parent_variant_id:'代码父版本', evidence_parent_ids:'证据父版本', method_family:'方法族',
  relation:'关系', edge_type:'边类型', direction:'方向', status:'状态', decision:'评估决定',
  metric:'主指标', wall_seconds:'运行时间（秒）', question:'研究问题', change_logic:'修改逻辑',
  changed_factors:'改动因素', method_components:'方法组件', conclusion:'经验结论',
  evidence_summary:'证据摘要', applicable_conditions:'适用条件', reason:'关系说明',
  shared_factors:'共享改动因素', target_change:'目标节点的本轮修改', source:'来源节点', target:'目标节点'
};
function detailValue(parent,key,value,depth=0){
  if(value==null || value==='' || (Array.isArray(value)&&value.length===0)){parent.textContent='未记录';return;}
  if(depth>2 && typeof value==='object'){parent.textContent=JSON.stringify(value);return;}
  if(Array.isArray(value)){
    const list=document.createElement('ul'); list.className='detail-list';
    value.forEach(item=>{const li=document.createElement('li'); detailValue(li,'',item,depth+1); list.appendChild(li);});
    parent.appendChild(list); return;
  }
  if(typeof value==='object'){
    const object=document.createElement('div'); object.className='detail-object';
    Object.entries(value).forEach(([childKey,childValue])=>{
      const row=document.createElement('div'); row.className='detail-row';
      const label=document.createElement('div'); label.className='detail-label'; label.textContent=FIELD_LABELS[childKey]||childKey;
      const body=document.createElement('div'); body.className='detail-value'; detailValue(body,childKey,childValue,depth+1);
      row.append(label,body); object.appendChild(row);
    });
    parent.appendChild(object); return;
  }
  parent.textContent=String(value);
  if(key==='metric')parent.classList.add('metric');
}
function renderDetails(kind, title, payload){
  const box=$('details'); box.replaceChildren();
  const h=document.createElement('h3'); h.textContent=title; box.appendChild(h);
  const k=document.createElement('div'); k.className='detail-kind'; k.textContent=kind; box.appendChild(k);
  if(payload && typeof payload==='object' && !Array.isArray(payload)){
    Object.entries(payload).forEach(([key,value])=>{
      const row=document.createElement('div'); row.className='detail-row';
      const label=document.createElement('div'); label.className='detail-label'; label.textContent=FIELD_LABELS[key]||key;
      const body=document.createElement('div'); body.className='detail-value'; detailValue(body,key,value);
      row.append(label,body); box.appendChild(row);
    });
  }else{
    const body=document.createElement('div'); body.className='detail-value'; detailValue(body,'',payload); box.appendChild(body);
  }
  if(payload && typeof payload==='object'){
    const raw=document.createElement('details'); raw.className='raw-details';
    const summary=document.createElement('summary'); summary.textContent='查看原始数据'; raw.appendChild(summary);
    const pre=document.createElement('pre'); pre.textContent=JSON.stringify(payload,null,2); raw.appendChild(pre); box.appendChild(raw);
  }
}
function showDetails(n, redraw=true){
  selectedNodeId=nodeId(n); selectedEdgeKey=null;
  renderDetails('节点', String(n.title || n.conclusion || n.method_family || label(n)), {
    id:nodeId(n), title:n.title, node_type:n.node_type, origin:n.origin, origin_reason:n.origin_reason, iteration:n.iteration,
    display_kind:n.display_kind, display_round:n.display_round, display_period:n.display_period,
    is_current_deployment:nodeIds(n).includes(deployedId()) && !!deployedId(),
    evaluation_context:n.evaluation_context, measurement_source_variant_id:n.measurement_source_variant_id,
    result_kind:n.result_kind, action_id:n.action_id, policy_version:n.policy_version,
    parent_variant_id:n.parent_variant_id, evidence_parent_ids:n.evidence_parent_ids,
    method_family:n.method_family || n.method?.family, relation:n.relation,
    status:n.status, decision:n.decision, metric:n.metric, wall_seconds:n.wall_seconds, question:n.question,
    change_logic:n.change_logic || n.change?.change_logic,
    changed_factors:n.changed_factors || n.method?.changed_factors,
    method_components:n.method_components || n.method?.components,
    conclusion:n.conclusion, evidence_summary:n.evidence_summary,
    applicable_conditions:n.applicable_conditions,
  });
  if(redraw)draw();
}
function showEdgeDetails(e){
  selectedEdgeKey=edgeKey(e); selectedNodeId=null;
  const source=findNode(e.source), target=findNode(e.target);
  renderDetails('有向边', `${edgeLabel(e)} · ${String(target?.title || label(target||{}))}`, {
    source:{id:e.source,title:source&&String(source.title || label(source))}, target:{id:e.target,title:target&&String(target.title || label(target))},
    relation:e.relation, edge_type:e.edge_type, direction:'source → target', reason:e.reason,
    shared_factors:e.shared_factors||[], target_change:e.target_change||changeOf(target),
  });
  draw();
}
function init(){
  const iterations=new Set(['all']); [...(method.nodes||[]),...(memory.nodes||[])].forEach(n=>{if(n.iteration!=null)iterations.add(String(n.iteration));});
  $('iteration').innerHTML=[...iterations].map(x=>`<option value="${x}">${x==='all'?'全部':('截至第 '+x+' 轮')}</option>`).join('');
  $('iteration').onchange=e=>{round=e.target.value;selectedNodeId=null;selectedEdgeKey=null;draw();};
  $('canvas').addEventListener('pointerdown',startPan);
  $('canvas').addEventListener('pointermove',event=>{if(dragging)moveDrag(event);else movePan(event);});
  $('canvas').addEventListener('pointerup',event=>{endDrag(event);endPan(event);});
  $('canvas').addEventListener('pointercancel',event=>{endDrag(event);endPan(event);});
  $('canvas').addEventListener('wheel',event=>{event.preventDefault();zoomAt(event,event.deltaY<0?1.12:1/1.12);},{passive:false});
  $('canvas').addEventListener('contextmenu',event=>event.preventDefault());
  $('canvas').addEventListener('click',event=>{if(event.target===$('canvas')){selectedNodeId=null;selectedEdgeKey=null;renderDetails('图','未选择','点击节点或有向边查看详情');draw();}});
  $('methodBtn').onclick=()=>{view='method';selectedNodeId=null;selectedEdgeKey=null;draw();};
  $('memoryBtn').onclick=()=>{view='memory';selectedNodeId=null;selectedEdgeKey=null;draw();};
  $('allBtn').onclick=()=>{round='all';$('iteration').value='all';selectedNodeId=null;selectedEdgeKey=null;draw();};
  $('zoomIn').onclick=()=>{const rect=$('canvas').getBoundingClientRect();zoomAt({clientX:rect.left+rect.width/2,clientY:rect.top+rect.height/2},1.25);};
  $('zoomOut').onclick=()=>{const rect=$('canvas').getBoundingClientRect();zoomAt({clientX:rect.left+rect.width/2,clientY:rect.top+rect.height/2},0.8);};
  $('resetView').onclick=resetView;
  renderRunStatus(); syncRunStatus(); setInterval(syncRunStatus,10000); draw();
}
init();
</script>
</body></html>'''
