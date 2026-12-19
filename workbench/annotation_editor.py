"""Shared frame editor with mode-specific controls and callbacks."""

import json

from workbench.server import threaded_server_functions


DATASET_ANNOTATION_HTML = r"""
<div class="yda" data-yoyo-dataset-annotation>
  <header class="yda__header">
    <div><h2>@@TITLE@@</h2><p id="yda-status">选择 datasets 下的数据集开始审阅</p></div>
    <div class="yda__dataset-picker">
      <label>数据集<select id="yda-dataset-select"><option value="">扫描中...</option></select></label>
      <label>本地路径<input id="yda-dataset-path" type="text" spellcheck="false"></label>
      <button class="yda__button yda__button--primary" id="yda-open" type="button">打开</button>
      <button class="yda__button" id="yda-preannotate" type="button">模型预标注</button>
    </div>
  </header>
@@SEQUENCE@@
  <main class="yda__workspace">
    <aside class="yda__sidebar">
      <div class="yda__list-tools">
        <input id="yda-search" type="search" placeholder="搜索文件或分组">
        <select id="yda-filter" aria-label="筛选标注状态">
          <option value="all">全部数据</option><option value="needs_yoyo">悠悠球待确认</option>
          <option value="needs_string">缺少绳线</option><option value="unresolved">待审阅</option>
          <option value="unreviewed">未核验</option><option value="reviewed">已核验</option>
        </select>
      </div>
      <div class="yda__list-summary" id="yda-list-summary">0 条数据</div>
      <ol class="yda__sample-list" id="yda-sample-list"></ol>
@@DASHBOARD@@
    </aside>
    <section class="yda__stage-panel">
      <div class="yda__toolbar" role="toolbar" aria-label="几何标注工具">
        <div class="yda__segmented" id="yda-tools">
          <button type="button" data-tool="select" class="is-active" title="选择和拖动标注">选择</button>
          <button type="button" data-tool="box" title="拖动绘制悠悠球框">悠悠球框</button>
          <button type="button" data-tool="backup-box" title="拖动绘制备用悠悠球框">备用球框</button>
          <button type="button" data-tool="string" title="逐点绘制绳线">绳线</button>
        </div>
        <button type="button" id="yda-finish-line" disabled>结束当前绳线</button>
        <button type="button" id="yda-undo" title="撤销最近一次几何修改">撤销</button>
        <button type="button" id="yda-reset" title="恢复到本次加载或上次保存的标注" disabled>重置</button>
        <button type="button" id="yda-delete" title="删除选中的绳线">删除绳线</button>
        <button type="button" id="yda-toggle-annotations" title="显示或隐藏标注（H）" aria-pressed="false">隐藏标注</button>
        <label class="yda__zoom">缩放<input id="yda-zoom" type="range" min="10" max="500" value="100" step="10"><output id="yda-zoom-value">100%</output></label>
      </div>
      <div class="yda__viewport" id="yda-viewport">
        <div class="yda__empty" id="yda-empty">尚未打开数据集</div>
        <div class="yda__canvas-layer">
          <canvas id="yda-canvas" tabindex="0"></canvas>
        </div>
      </div>
      <div class="yda__navigation">
        <button type="button" id="yda-prev" title="上一条">上一条</button>
        <output id="yda-position">0 / 0</output>
        <button type="button" id="yda-next" title="下一条">下一条</button>
      </div>
    </section>
    <aside class="yda__editor">
      <fieldset id="yda-fields" disabled>
        <div class="yda__editor-scroll">
          <div class="yda__section-heading"><span class="yda__section-title">悠悠球识别</span><button type="button" id="yda-promote-yoyo" hidden>设为正在使用的球</button></div>
          <div class="yda__yoyo-selector"><button type="button" id="yda-prev-yoyo" title="上一只悠悠球">上一只</button><output id="yda-yoyo-selection">正在使用的球</output><button type="button" id="yda-next-yoyo" title="下一只悠悠球">下一只</button></div>
          <label>可见状态<select id="yda-yoyo-visibility"><option value="visible">完整可见</option><option value="partial">部分可见</option><option value="not_visible">不可见</option><option value="uncertain">不确定</option></select></label>
          <label id="yda-yoyo-not-visible-reason-field" hidden>不可见原因<select id="yda-yoyo-not-visible-reason"><option value="">请选择</option><option value="occluded">被遮挡</option><option value="out_of_frame">画面外</option><option value="absent">不存在</option></select></label>
          <label>招式方向<select id="yda-trick-orientation"><option value="normal">常规（normal）</option><option value="horizontal">水平（horizontal）</option><option value="not_applicable">不适用（not_applicable）</option></select></label>
          <label>画面朝向<select id="yda-presentation-orientation"><option value="frontal">正面（frontal）</option><option value="edge_horizontal">侧面横向（edge_horizontal）</option><option value="edge_vertical">侧面纵向（edge_vertical）</option><option value="unknown">未知（unknown）</option></select></label>
          <div class="yda__coords"><label>X1<input id="yda-x1" type="number" min="0" step="1"></label><label>Y1<input id="yda-y1" type="number" min="0" step="1"></label><label>X2<input id="yda-x2" type="number" min="0" step="1"></label><label>Y2<input id="yda-y2" type="number" min="0" step="1"></label></div>
          <button type="button" id="yda-clear-box">清除悠悠球框</button>
          <button type="button" id="yda-delete-backup" hidden>删除当前备用球</button>
          <legend>绳线识别</legend>
          <label>可见状态<select id="yda-string-visibility"><option value="visible">清晰可见</option><option value="partial">模糊可见</option><option value="not_visible">不可见</option><option value="uncertain">不确定</option></select></label>
          <label>审阅状态<select id="yda-review-status"><option value="approved">已批准</option><option value="reviewed">已审阅</option><option value="needs_review">需要审阅</option><option value="unresolved">未解决</option></select></label>
          <div class="yda__line-list" id="yda-line-list"></div>
          <div class="yda__line-actions"><button type="button" id="yda-add-line">新增绳线</button><button type="button" id="yda-redraw-lines">重绘绳线</button><button type="button" id="yda-clear-lines">标记为不可见</button></div>
        </div>
        <div class="yda__record">
          <span id="yda-dirty" role="status" aria-live="polite"></span>
          <legend>记录</legend>
          <label>审阅者<input id="yda-reviewer" type="text" value="workbench-reviewer" maxlength="80"></label>
          <div class="yda__validation" id="yda-validation" role="status"></div>
          <div class="yda__record-actions">
            <button class="yda__button yda__review" id="yda-review" type="button">核验完成</button>
            <button class="yda__button yda__button--primary yda__save" id="yda-save" type="button">保存标注</button>
@@SYNC@@
          </div>
        </div>
      </fieldset>
    </aside>
  </main>
  <div class="yda__toast" id="yda-toast" role="status" aria-live="polite"></div>
</div>
"""


DATASET_ANNOTATION_CSS = r"""
.yda { --ink:#202420; --muted:#687068; --line:#d7ddd7; --surface:#fff; --soft:#f4f6f3; --accent:#176b55; --danger:#b63b3b; background:var(--surface); color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,sans-serif; width:100%; }
.yda * { box-sizing:border-box; }
.yda button,.yda input,.yda select,.yda textarea { font:inherit; letter-spacing:0; }
.yda h2,.yda h3,.yda p { margin:0; color:var(--ink); }
.yda h2 { font-size:22px; }
.yda h3 { font-size:14px; overflow-wrap:anywhere; }
.yda__header { align-items:end; border-bottom:1px solid var(--line); display:grid; gap:24px; grid-template-columns:minmax(0,1fr) minmax(0,760px); padding:16px 4px; }
.yda__header > div { min-width:0; }
.yda__header p { color:var(--muted); font-size:12px; height:18px; line-height:18px; margin-top:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.yda__dataset-picker { align-items:end; display:grid; gap:8px; grid-template-columns:minmax(130px,190px) minmax(180px,1fr) auto auto; min-width:0; width:100%; }
.yda label { color:#505750; display:grid; font-size:11px; font-weight:650; gap:5px; }
.yda input,.yda select,.yda textarea { background:#fff; border:1px solid #c9d0c9; border-radius:5px; color:var(--ink); min-width:0; padding:7px 9px; width:100%; }
.yda input,.yda select { height:36px; }
.yda textarea { resize:vertical; }
.yda button,.yda__button { background:#fff; border:1px solid #c7cec7; border-radius:6px; color:#303630; cursor:pointer; font-size:12px; font-weight:650; min-height:34px; padding:7px 11px; }
.yda button:hover { background:var(--soft); }
.yda button:disabled { cursor:not-allowed; opacity:.42; }
.yda__button--primary { background:var(--accent)!important; border-color:var(--accent)!important; color:#fff!important; }
.yda__workspace { display:grid; grid-template-columns:240px minmax(0,1fr) 330px; height:clamp(700px,calc(100dvh - 100px),960px); min-height:0; overflow:hidden; }
.yda__sidebar { border-right:1px solid var(--line); display:grid; grid-template-rows:auto auto minmax(0,1fr); min-height:0; min-width:0; overflow:hidden; }
.yda__list-tools { display:grid; gap:7px; padding:12px; }
.yda__list-summary { border-bottom:1px solid var(--line); color:var(--muted); font-size:11px; padding:0 12px 9px; }
.yda__sample-list { list-style:none; margin:0; min-height:0; overflow:auto; overscroll-behavior:contain; padding:0; scrollbar-gutter:stable; }
.yda__sample-list li { height:82px; overflow:hidden; }
.yda__sample-list button { height:82px; align-items:flex-start; border:0; border-bottom:1px solid #e6e9e5; border-radius:0; display:grid; gap:3px; min-height:62px; padding:9px 12px; text-align:left; width:100%; }
.yda__sample-list button.is-active { background:#e5f3ed; box-shadow:inset 3px 0 var(--accent); }
.yda__sample-title { display:block; font-size:11px; font-weight:700; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; width:100%; }
.yda__sample-meta { color:var(--muted); display:flex; font-size:10px; gap:7px; width:100%; }
.yda__badges { display:flex; gap:4px; }
.yda__badge { background:#edf0ed; border-radius:3px; color:#4f5750; font-size:9px; padding:2px 4px; }
.yda__badge--warn { background:#f8eadc; color:#8b531a; }
.yda__badge--ok { background:#dceee7; color:#0c5a44; }
.yda__stage-panel { background:#202320; display:grid; grid-template-rows:auto minmax(0,1fr) auto; min-width:0; overflow:hidden; }
.yda__toolbar,.yda__navigation { align-items:center; background:#f5f7f4; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:7px; min-height:50px; padding:8px 10px; }
.yda__segmented { display:flex; }
.yda__segmented button { border-radius:0; }
.yda__segmented button:first-child { border-radius:5px 0 0 5px; }
.yda__segmented button:last-child { border-radius:0 5px 5px 0; }
.yda__segmented button + button { border-left:0; }
.yda__segmented button.is-active { background:#dceee7; color:#0c5a44; }
.yda__zoom { align-items:center; display:flex; gap:6px; grid-auto-flow:column; margin-left:auto; }
.yda__zoom input { accent-color:var(--accent); height:auto; padding:0; width:150px; }
.yda__zoom output { min-width:38px; }
.yda__viewport { contain:size layout paint; min-height:0; min-width:0; overflow:auto; overscroll-behavior:contain; position:relative; }
.yda__canvas-layer { display:grid; min-height:100%; min-width:100%; place-items:center; width:max-content; }
.yda__viewport canvas { background:#101210 center/100% 100% no-repeat; cursor:default; display:none; touch-action:none; }
.yda__viewport canvas.is-ready { display:block; }
.yda__viewport canvas[data-tool="box"] { cursor:crosshair; }
.yda__viewport canvas[data-tool="string"] { cursor:copy; }
.yda__empty { color:#b9c0ba; font-size:13px; position:absolute; }
.yda__navigation { border-bottom:0; border-top:1px solid var(--line); justify-content:center; }
.yda__navigation output { color:#4e554f; font-size:12px; min-width:90px; text-align:center; }
.yda__editor { border-left:1px solid var(--line); display:grid; grid-template-rows:minmax(0,1fr); min-height:0; overflow:hidden; padding:12px; }
#yda-dirty { color:#9a5e20; font-size:10px; position:absolute; right:0; top:0; }
.yda fieldset { border:0; display:grid; grid-template-rows:minmax(0,1fr) auto; height:100%; margin:0; min-height:0; padding:0; }
.yda fieldset:disabled { opacity:.48; }
.yda legend { border-top:1px solid var(--line); font-size:12px; font-weight:750; margin-top:12px; padding-top:11px; width:100%; }
.yda fieldset label { margin-top:7px; }
.yda__editor-scroll { min-height:0; overflow:auto; padding-right:5px; scrollbar-gutter:stable; }
.yda__editor-scroll > legend:first-child { border-top:0; margin-top:0; }
.yda__section-heading { align-items:center; border-top:0; display:flex; justify-content:space-between; margin-top:0; min-height:34px; padding:0; }
.yda__section-title { font-size:12px; font-weight:750; }
.yda__section-heading button { min-height:30px; padding:5px 8px; }
.yda__record { background:var(--surface); border-top:1px solid var(--line); padding-top:9px; position:relative; }
.yda__record legend { border-top:0; margin-top:0; padding-top:0; }
.yda__record textarea { min-height:48px; resize:none; }
.yda__record-actions { display:grid; gap:6px; grid-template-columns:1fr 1fr; }
.yda__review.is-reviewed { background:#dceee7; border-color:#84b9a7; color:#0c5a44; }
.yda__coords { display:grid; gap:6px; grid-template-columns:1fr 1fr; margin:9px 0; }
.yda__yoyo-selector { align-items:center; display:grid; gap:6px; grid-template-columns:auto minmax(0,1fr) auto auto; margin:8px 0; }
.yda__yoyo-selector output { color:var(--muted); font-size:11px; overflow:hidden; text-align:center; text-overflow:ellipsis; white-space:nowrap; }
.yda__line-list { display:grid; gap:5px; margin:9px 0; }
.yda__line-actions { display:grid; gap:6px; grid-template-columns:1fr 1fr; }
.yda__line-actions #yda-clear-lines { grid-column:1/-1; }
.yda__line-row { align-items:center; background:var(--soft); display:flex; font-size:10px; justify-content:space-between; padding:6px 8px; }
.yda__line-row.is-active { box-shadow:inset 3px 0 #d68b27; }
.yda__validation { color:var(--danger); font-size:11px; min-height:22px; padding-top:5px; }
.yda__save { width:100%; }
.yda__toast { background:#202420; border-radius:5px; bottom:24px; color:#fff; font-size:12px; left:50%; opacity:0; padding:9px 13px; pointer-events:none; position:fixed; transform:translate(-50%,8px); transition:.16s; z-index:50; }
.yda__toast.is-visible { opacity:1; transform:translate(-50%,0); }
@media (max-width:1120px) { .yda__workspace { grid-template-columns:210px minmax(0,1fr) 300px; } }
@media (max-width:820px) { .yda__header { align-items:stretch; grid-template-columns:minmax(0,1fr); } .yda__dataset-picker { grid-template-columns:1fr; width:100%; } .yda__workspace { display:flex; flex-direction:column; height:auto; } .yda__sidebar { border-bottom:1px solid var(--line); border-right:0; flex:none; height:270px; } .yda__stage-panel { min-height:520px; } .yda__editor { border-left:0; border-top:1px solid var(--line); max-height:none; min-height:0; overflow:visible; } .yda__editor fieldset { display:block; height:auto; } .yda__editor-scroll { overflow:visible; padding-right:0; } .yda__record { margin-top:12px; } }
"""


DATASET_ANNOTATION_JS = r"""
if (element.dataset.initialized === "true") return;
element.dataset.initialized = "true";
const {mode, api} = @@CONFIG@@;
const grouped = mode !== "dataset", temporal = mode === "temporal";
const $ = selector => element.querySelector(selector);
const canvas = $("#yda-canvas");
const ctx = canvas.getContext("2d");
const viewport = $("#yda-viewport");
const state = {dataset:null,currentGroup:null,samples:[],filtered:[],current:-1,sample:null,image:null,tool:"select",zoom:1,annotationsVisible:true,activeYoyo:null,backups:[],selectedBackup:-1,lines:[],baseline:null,activeLine:null,selectedLine:null,selectedPoint:null,drag:null,history:[],redrawPending:false,loadSerial:0,dirty:false};
let toastTimer = null;
let zoomAnchor = null;
let paintFrame = null;
let paintedImage = null;
function renderCanvas(){
  if(paintFrame!==null)return;
  paintFrame=requestAnimationFrame(()=>{paintFrame=null;drawCanvas();renderLineList();syncCoordinateInputs();});
}
const toast = message => { const node=$("#yda-toast"); node.textContent=message; node.classList.add("is-visible"); clearTimeout(toastTimer); toastTimer=setTimeout(()=>node.classList.remove("is-visible"),1800); };
const escapeHtml = value => String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fileUrl = path => { const config=window.gradio_config||{}; const root=String(config.root||window.location.origin).replace(/\/$/,""); const prefix=`/${String(config.api_prefix||"gradio_api").replace(/^\/+|\/+$/g,"")}`; return `${root}${prefix}/file=${encodeURIComponent(path)}`; };
const cloneYoyo = value => value?JSON.parse(JSON.stringify(value)):null;
const selectedYoyo = () => state.selectedBackup<0?state.activeYoyo:state.backups[state.selectedBackup];
const cloneGeometry = () => ({activeYoyo:cloneYoyo(state.activeYoyo),backups:state.backups.map(cloneYoyo),lines:state.lines.map(line=>line.map(point=>point.slice()))});
const editorSnapshot = () => ({...cloneGeometry(),yoyoVisibility:$("#yda-yoyo-visibility").value,yoyoNotVisibleReason:$("#yda-yoyo-not-visible-reason").value,trickOrientation:$("#yda-trick-orientation").value,presentationOrientation:$("#yda-presentation-orientation").value,stringVisibility:$("#yda-string-visibility").value,reviewStatus:$("#yda-review-status").value});
function pushHistory(){ state.history.push(cloneGeometry()); if(state.history.length>60)state.history.shift(); }
function syncReviewButton(){ const button=$("#yda-review"),reviewed=Boolean(state.sample?.reviewed);button.disabled=!state.sample||state.dirty;button.classList.toggle("is-reviewed",reviewed);button.textContent=reviewed?"取消核验":"核验完成"; }
function syncYoyoFields(){const selected=selectedYoyo(),visibility=$("#yda-yoyo-visibility").value,notVisible=visibility==="not_visible",isBackup=state.selectedBackup>=0;$("#yda-yoyo-not-visible-reason-field").hidden=!notVisible;$("#yda-yoyo-not-visible-reason").disabled=!notVisible;["x1","y1","x2","y2"].forEach(name=>$("#yda-"+name).disabled=notVisible);$("#yda-clear-box").disabled=notVisible;$("#yda-delete-backup").hidden=!isBackup;$("#yda-delete-backup").disabled=!isBackup;$("#yda-yoyo-selection").textContent=isBackup?`备用球 ${state.selectedBackup+1} / ${state.backups.length}`:"正在使用的球";const boxTool=element.querySelector('#yda-tools button[data-tool="box"]');boxTool.disabled=notVisible;if(notVisible&&state.tool==="box")setTool("select");$("#yda-prev-yoyo").disabled=state.selectedBackup<0;$("#yda-next-yoyo").disabled=state.backups.length===0;}
function syncPresentationOrientation(){const trick=$("#yda-trick-orientation").value,presentation=$("#yda-presentation-orientation"),allowed={normal:["frontal","edge_vertical"],horizontal:["edge_horizontal"],not_applicable:["unknown"]}[trick]||["unknown"],labels={frontal:"正面（frontal）",edge_horizontal:"侧面横向（edge_horizontal）",edge_vertical:"侧面纵向（edge_vertical）",unknown:"未知（unknown）"},current=presentation.value,next=allowed.includes(current)?current:allowed[0];presentation.replaceChildren(...allowed.map(value=>new Option(labels[value],value)));presentation.value=next;$("#yda-promote-yoyo").hidden=state.selectedBackup<0;}
function syncSelectedYoyo(){const selected=selectedYoyo()||{visibility:"uncertain",not_visible_reason:"",trick_orientation:state.selectedBackup>=0?"horizontal":"normal",presentation_orientation:state.selectedBackup>=0?"edge_horizontal":"frontal",bbox_pixel:null};$("#yda-yoyo-visibility").value=selected.visibility||"uncertain";$("#yda-yoyo-not-visible-reason").value=selected.not_visible_reason||"";$("#yda-trick-orientation").value=selected.trick_orientation|| (state.selectedBackup>=0?"horizontal":"normal");$("#yda-presentation-orientation").value=selected.presentation_orientation||"unknown";syncPresentationOrientation();if(selectedYoyo())selectedYoyo().presentation_orientation=$("#yda-presentation-orientation").value;syncYoyoFields();syncCoordinateInputs();renderCanvas();}
function selectYoyo(index){if(index<-1||index>=state.backups.length)return;state.selectedBackup=index;syncSelectedYoyo();canvas.focus({preventScroll:true});}
function syncResetButton(){ $("#yda-reset").disabled=!state.sample||!state.dirty; }
function syncAnnotationVisibility(){ const button=$("#yda-toggle-annotations");button.textContent=state.annotationsVisible?"隐藏标注":"显示标注";button.setAttribute("aria-pressed",String(!state.annotationsVisible)); }
function setAnnotationsVisible(visible){ state.annotationsVisible=Boolean(visible);syncAnnotationVisibility();renderCanvas(); }
function toggleAnnotations(){ if(state.annotationsVisible&&state.activeLine!==null)finishLine();if(state.annotationsVisible&&state.tool!=="select")setTool("select");setAnnotationsVisible(!state.annotationsVisible); }
function markDirty(){ state.dirty=true;if(temporal)syncGroup(); $("#yda-dirty").textContent="未保存"; syncReviewButton();syncResetButton();renderCanvas(); }
function applyGeometry(value){ state.activeYoyo=cloneYoyo(value.activeYoyo);state.backups=(value.backups||[]).map(cloneYoyo);state.lines=(value.lines||[]).map(line=>line.map(point=>point.slice()));state.activeLine=null;state.selectedLine=null;state.selectedPoint=null;state.redrawPending=false;syncSelectedYoyo();markDirty(); }
function setTool(tool){ if(tool!=="select"&&!state.annotationsVisible)setAnnotationsVisible(true);state.tool=tool; canvas.dataset.tool=tool; element.querySelectorAll("#yda-tools button").forEach(button=>button.classList.toggle("is-active",button.dataset.tool===tool)); $("#yda-finish-line").disabled=tool!=="string"||state.activeLine===null; }
function setZoom(value,anchor=zoomAnchor){ const percent=Math.max(10,Math.min(500,Math.round(Number(value)/10)*10));if(!state.image){state.zoom=percent/100;$("#yda-zoom").value=String(percent);$("#yda-zoom-value").textContent=`${percent}%`;return;}const beforeCanvas=canvas.getBoundingClientRect(),beforeViewport=viewport.getBoundingClientRect(),x=anchor?.x??(beforeViewport.left+beforeViewport.width/2),y=anchor?.y??(beforeViewport.top+beforeViewport.height/2),rx=Math.max(0,Math.min(1,(x-beforeCanvas.left)/beforeCanvas.width)),ry=Math.max(0,Math.min(1,(y-beforeCanvas.top)/beforeCanvas.height));state.zoom=percent/100;$("#yda-zoom").value=String(percent);$("#yda-zoom-value").textContent=`${percent}%`;drawCanvas();const afterCanvas=canvas.getBoundingClientRect(),afterViewport=viewport.getBoundingClientRect(),contentX=afterCanvas.left-afterViewport.left+viewport.scrollLeft+rx*afterCanvas.width,contentY=afterCanvas.top-afterViewport.top+viewport.scrollTop+ry*afterCanvas.height;viewport.scrollLeft=Math.max(0,contentX-(x-afterViewport.left));viewport.scrollTop=Math.max(0,contentY-(y-afterViewport.top)); }
function canvasPoint(event){ const rect=canvas.getBoundingClientRect(); const sx=state.image.naturalWidth/rect.width, sy=state.image.naturalHeight/rect.height; return [Math.max(0,Math.min(state.image.naturalWidth,(event.clientX-rect.left)*sx)),Math.max(0,Math.min(state.image.naturalHeight,(event.clientY-rect.top)*sy))]; }
function lineDistance(point,a,b){ const dx=b[0]-a[0],dy=b[1]-a[1],l=dx*dx+dy*dy; if(!l)return Math.hypot(point[0]-a[0],point[1]-a[1]); const t=Math.max(0,Math.min(1,((point[0]-a[0])*dx+(point[1]-a[1])*dy)/l)); return Math.hypot(point[0]-a[0]-t*dx,point[1]-a[1]-t*dy); }
function hitTest(point){if(!state.annotationsVisible)return null;const radius=12/state.zoom;for(let li=0;li<state.lines.length;li++){for(let pi=0;pi<state.lines[li].length;pi++){if(Math.hypot(point[0]-state.lines[li][pi][0],point[1]-state.lines[li][pi][1])<=radius)return {type:"point",line:li,point:pi};}}const selected=selectedYoyo();if(selected?.bbox_pixel){const b=selected.bbox_pixel,corners=[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]];for(let i=0;i<4;i++)if(Math.hypot(point[0]-corners[i][0],point[1]-corners[i][1])<=radius)return {type:"corner",corner:i};}for(let li=0;li<state.lines.length;li++){const line=state.lines[li];for(let i=1;i<line.length;i++)if(lineDistance(point,line[i-1],line[i])<=radius)return {type:"line",line:li,segment:i};}return null;}
function drawYoyoBox(record,color,selected){if(!record?.bbox_pixel)return;const b=record.bbox_pixel,scale=state.image.naturalWidth/canvas.width;ctx.strokeStyle=color;ctx.lineWidth=(selected?4:3)*scale;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
function drawCanvas(){ if(!state.image||!viewport.clientWidth||!viewport.clientHeight)return; const w=state.image.naturalWidth,h=state.image.naturalHeight; const maxWidth=Math.max(180,$("#yda-viewport").clientWidth-24), maxHeight=Math.max(180,$("#yda-viewport").clientHeight-24); const fit=Math.min(maxWidth/w,maxHeight/h,1); const cssW=Math.round(w*fit*state.zoom),cssH=Math.round(h*fit*state.zoom); const dpr=window.devicePixelRatio||1; const pixelW=Math.max(1,Math.round(cssW*dpr)),pixelH=Math.max(1,Math.round(cssH*dpr));if(canvas.width!==pixelW)canvas.width=pixelW;if(canvas.height!==pixelH)canvas.height=pixelH;if(canvas.style.width!==`${cssW}px`)canvas.style.width=`${cssW}px`;if(canvas.style.height!==`${cssH}px`)canvas.style.height=`${cssH}px`;ctx.setTransform(dpr*cssW/w,0,0,dpr*cssH/h,0,0);ctx.clearRect(0,0,w,h);if(paintedImage!==state.image){canvas.style.backgroundImage=`url("${state.image.src}")`;paintedImage=state.image;}if(!state.annotationsVisible)return;const scale=w/cssW;drawYoyoBox(state.activeYoyo,"#35d39a",state.selectedBackup<0);state.backups.forEach((item,index)=>drawYoyoBox(item,"#f0a64b",state.selectedBackup===index));state.lines.forEach((line,index)=>{if(line.length<1)return;const lineColor=index===state.selectedLine?"#ffae42":"#43b8ff";ctx.strokeStyle=lineColor;ctx.lineWidth=(index===state.selectedLine?4:3)*scale;ctx.beginPath();ctx.moveTo(line[0][0],line[0][1]);line.slice(1).forEach(p=>ctx.lineTo(p[0],p[1]));ctx.stroke();line.forEach((p,pointIndex)=>{const selected=state.selectedLine===index&&state.selectedPoint?.line===index&&state.selectedPoint?.point===pointIndex;ctx.fillStyle=selected?"#ff4d4f":lineColor;ctx.strokeStyle=selected?"#fff":lineColor;ctx.lineWidth=(selected?2:0)*scale;ctx.beginPath();ctx.arc(p[0],p[1],(selected?7:4.5)*scale,0,Math.PI*2);ctx.fill();if(selected)ctx.stroke();});}); }
let lineListKey="";
function renderLineList(){ const key=JSON.stringify([state.selectedLine,state.lines.map(line=>line.length)]);if(key===lineListKey)return;lineListKey=key; const node=$("#yda-line-list"); node.innerHTML=state.lines.length?state.lines.map((line,index)=>`<button type="button" class="yda__line-row ${index===state.selectedLine?'is-active':''}" data-line="${index}"><span>绳线 ${index+1}</span><span>${line.length} 个点</span></button>`).join(""):"<div class='yda__line-row'><span>没有绳线</span></div>"; node.querySelectorAll("button").forEach(button=>button.onclick=()=>{state.selectedLine=Number(button.dataset.line);state.selectedPoint=null;renderCanvas();renderLineList();}); }
function syncCoordinateInputs(){ const values=selectedYoyo()?.bbox_pixel||["","","",""]; ["x1","y1","x2","y2"].forEach((name,index)=>$("#yda-"+name).value=values[index]); }
function filteredSamples(){ const query=$("#yda-search").value.trim().toLowerCase(),filter=$("#yda-filter").value; return state.samples.filter(sample=>{ const text=`${sample.name} ${sample.group}`.toLowerCase(); if(query&&!text.includes(query))return false; if(filter==="needs_yoyo"&&!sample.yoyo_needs_review)return false; if(filter==="needs_string"&&sample.string_count>0)return false; if(filter==="unresolved"&&!['unresolved','needs_review'].includes(sample.review_status))return false; if(filter==="unreviewed"&&sample.reviewed)return false; if(filter==="reviewed"&&!sample.reviewed)return false; return true; }); }
function yoyoStateText(sample){if(sample.yoyo_visibility==="visible")return "完整可见";if(sample.yoyo_visibility==="partial")return "部分可见";if(sample.yoyo_visibility==="uncertain")return "不确定";return {occluded:"被遮挡",out_of_frame:"画面外",absent:"不存在"}[sample.yoyo_not_visible_reason]||"不可见";}
const sampleList=$("#yda-sample-list");
const sampleRowHeight=82;
let sampleListVersion=0,sampleWindowKey="",sampleScrollFrame=null;
function renderSampleWindow(){
  const start=Math.max(0,Math.floor(sampleList.scrollTop/sampleRowHeight)-4);
  const end=Math.min(state.filtered.length,start+Math.ceil(sampleList.clientHeight/sampleRowHeight)+8);
  const key=`${sampleListVersion}:${start}:${end}:${state.sample?.key}`;
  if(key===sampleWindowKey)return;
  sampleWindowKey=key;
  const top=`<li aria-hidden="true" style="height:${start*sampleRowHeight}px"></li>`;
  const bottom=`<li aria-hidden="true" style="height:${Math.max(0,state.filtered.length-end)*sampleRowHeight}px"></li>`;
  sampleList.innerHTML=top+state.filtered.slice(start,end).map(sample=>`<li><button type="button" data-key="${escapeHtml(sample.key)}" class="${state.sample?.key===sample.key?'is-active':''}"><span class="yda__sample-title">${escapeHtml(sample.name)}</span><span class="yda__sample-meta"><span>${escapeHtml(sample.group)}</span><span>f${sample.frame_index??'-'}</span></span><span class="yda__badges"><span class="yda__badge ${sample.yoyo_needs_review?'yda__badge--warn':'yda__badge--ok'}">悠悠球 ${yoyoStateText(sample)}</span><span class="yda__badge">备用球 ${sample.backup_yoyo_count||0}</span><span class="yda__badge ${sample.string_count?'':'yda__badge--warn'}">绳线 ${sample.string_count}</span><span class="yda__badge ${sample.reviewed?'yda__badge--ok':'yda__badge--warn'}">${sample.reviewed?'已核验':'未核验'}</span></span></button></li>`).join("")+bottom;
}
function syncSampleSelection(){
  sampleList.querySelectorAll("button[data-key]").forEach(button=>button.classList.toggle("is-active",button.dataset.key===state.sample?.key));
}
function renderSamples(){
  state.filtered=filteredSamples();sampleListVersion++;
  const reviewed=state.samples.filter(sample=>sample.reviewed).length;
  $("#yda-list-summary").textContent=`${state.filtered.length} / ${state.samples.length} · 已核验 ${reviewed}`;
  sampleList.scrollTop=Math.min(sampleList.scrollTop,Math.max(0,state.filtered.length*sampleRowHeight-sampleList.clientHeight));
  renderSampleWindow();
}
sampleList.addEventListener("click",event=>{const button=event.target.closest("button[data-key]");if(button)selectSample(button.dataset.key);});
sampleList.addEventListener("scroll",()=>{if(sampleScrollFrame!==null)return;sampleScrollFrame=requestAnimationFrame(()=>{sampleScrollFrame=null;renderSampleWindow();});},{passive:true});
new ResizeObserver(()=>renderSampleWindow()).observe(sampleList);
const normalizedDatasetPath = value => String(value||"").replace(/\\/g,"/").replace(/\/+$/,"").toLowerCase();
const datasetNameFromPath = value => String(value||"").split(/[\\/]/).filter(Boolean).at(-1)||String(value||"");
function syncDatasetChoice(path){ const select=$("#yda-dataset-select"),normalized=normalizedDatasetPath(path);let option=Array.from(select.options).find(item=>normalizedDatasetPath(item.value)===normalized);if(!option&&path){option=new Option(datasetNameFromPath(path),path);select.add(option);}if(option)select.value=option.value; }
let datasetListRequest=0,datasetListPending=null,datasetOpenSerial=0,datasetChoiceSerial=0;
async function refreshDatasetOptions(preferredPath=""){
  const request=++datasetListRequest,choice=datasetChoiceSerial;
  if(!datasetListPending)datasetListPending=server[api.list]().finally(()=>{datasetListPending=null;});
  const datasets=await datasetListPending;
  if(request!==datasetListRequest)return datasets;
  const select=$("#yda-dataset-select"),selectedPath=(choice===datasetChoiceSerial?preferredPath:"")||select.value||$("#yda-dataset-path").value.trim();
  const options=datasets.map(item=>({name:item.name,path:item.path}));
  if(selectedPath&&!options.some(item=>normalizedDatasetPath(item.path)===normalizedDatasetPath(selectedPath)))options.push({name:datasetNameFromPath(selectedPath),path:selectedPath});
  if(!options.length)options.push({name:"未发现数据集",path:""});
  const wanted=new Set(options.map(item=>normalizedDatasetPath(item.path)));
  for(const option of Array.from(select.options))if(!wanted.has(normalizedDatasetPath(option.value)))option.remove();
  for(const item of options){
    const option=Array.from(select.options).find(option=>normalizedDatasetPath(option.value)===normalizedDatasetPath(item.path));
    if(!option)select.add(new Option(item.name,item.path));else if(option.textContent!==item.name)option.textContent=item.name;
  }
  syncDatasetChoice(selectedPath);
  return datasets;
}
const temporalSampleCache=new Map(), temporalImageCache=new Map();
function cached(cache,key,create) {
  if(!temporal)return create();
  if(!cache.has(key)){
    cache.set(key,create());
    if(cache.size>5)cache.delete(cache.keys().next().value);
  }
  return cache.get(key);
}
function loadSample(key){
  return cached(temporalSampleCache,key,()=>server[api.load]({dataset_path:state.dataset.dataset_path,sample_key:key})
    .catch(error=>{temporalSampleCache.delete(key);throw error;}));
}
function imageFor(path){
  return cached(temporalImageCache,path,()=>{const image=new Image();image.src=fileUrl(path);return image;});
}
async function selectSample(key){ if(state.dirty&&!window.confirm("当前修改尚未保存，确定切换数据吗？"))return; const request=++state.loadSerial;state.image=null;state.zoom=1;zoomAnchor=null;viewport.scrollLeft=0;viewport.scrollTop=0;$("#yda-zoom").value="100";$("#yda-zoom-value").textContent="100%";canvas.classList.remove("is-ready");$("#yda-empty").hidden=false;$("#yda-empty").textContent="正在加载图像...";$("#yda-status").textContent="正在加载标注..."; try{ const result=await loadSample(key);if(request!==state.loadSerial)return; state.sample=result; const annotation=result.annotation; state.activeYoyo=cloneYoyo(annotation.active_yoyo); state.backups=(annotation.backup_yoyos||[]).map(cloneYoyo);state.selectedBackup=-1; state.lines=(annotation.string_polylines_pixel||[]).map(line=>line.map(point=>point.map(Number))); state.activeLine=null;state.selectedLine=null;state.history=[];state.dirty=false; $("#yda-dirty").textContent=result.reviewed?"已核验":"已加载"; $("#yda-fields").disabled=false; syncSelectedYoyo(); $("#yda-string-visibility").value=annotation.string_visibility||"uncertain"; const status=annotation.string_review_status||"unresolved"; $("#yda-review-status").value=['approved','reviewed','needs_review','unresolved'].includes(status)?status:"unresolved"; $("#yda-validation").textContent="";state.baseline=editorSnapshot();syncReviewButton();syncResetButton(); const image=imageFor(result.image_path);image.onload=()=>{if(request!==state.loadSerial)return;state.image=image;canvas.classList.add("is-ready");$("#yda-empty").hidden=true;renderCanvas();}; image.onerror=()=>{if(request===state.loadSerial){$("#yda-empty").textContent="图像加载失败";toast("图像加载失败");}}; if(image.complete&&image.naturalWidth)image.onload();
 state.current=state.samples.findIndex(item=>item.key===key);
 if(temporal)for(const sample of [state.samples[state.current-1],state.samples[state.current+1]]){
   if(sample){imageFor(sample.image_path);loadSample(sample.key).catch(()=>{});}
 }
 $("#yda-position").textContent=`${state.current+1} / ${state.samples.length}`; $("#yda-prev").disabled=state.current<=0;$("#yda-next").disabled=state.current>=state.samples.length-1; syncSampleSelection();renderLineList();syncCoordinateInputs(); $("#yda-status").textContent=result.label_path;$("#yda-status").title=result.label_path; }catch(error){if(request===state.loadSerial)toast(`加载失败：${error?.message||error}`);} }
function installDataset(result){
  if(grouped){installGroups(result);return;}
  state.dataset=result;state.samples=result.samples;state.sample=null;state.dirty=false;renderSamples();$("#yda-status").textContent=`已加载 ${result.sample_count} 条数据${result.error_count?`，${result.error_count} 条无法读取`:''}`;}
async function openDataset(){
  const path=$("#yda-dataset-path").value.trim();
  if(!path)return toast("请输入或选择数据集路径");
  if(state.dirty&&!window.confirm("当前修改尚未保存，确定打开其他数据集吗？"))return;
  const request=++datasetOpenSerial,choice=datasetChoiceSerial;
  state.loadSerial++;
  $("#yda-status").textContent="正在扫描数据集...";
  try{
    const result=await server[api.open]({dataset_path:path});
    if(request!==datasetOpenSerial)return;
    if(choice===datasetChoiceSerial){$("#yda-dataset-path").value=result.dataset_path;syncDatasetChoice(result.dataset_path);}
    installDataset(result);
    await selectSample(state.samples[0].key);
  }catch(error){if(request!==datasetOpenSerial)return;$("#yda-status").textContent="数据集打开失败";toast(error?.message||error);}
}
function finishLine(){ if(state.activeLine===null)return; if(state.lines[state.activeLine].length<2)state.lines.splice(state.activeLine,1); state.activeLine=null;$("#yda-finish-line").disabled=true;markDirty(); }
function startNewLine(recordHistory=true){ if(!state.image)return toast("请先加载图像");if(state.activeLine!==null)finishLine();if(recordHistory)pushHistory();state.lines.push([]);state.activeLine=state.lines.length-1;state.selectedLine=state.activeLine;state.redrawPending=false;setTool("string");$("#yda-finish-line").disabled=false;renderCanvas();renderLineList();toast("在图像上逐点绘制，双击或点击结束当前绳线"); }
function deleteSelectedPoint(){const selected=state.selectedPoint;if(!selected||state.selectedLine!==selected.line)return false;const line=state.lines[selected.line];if(!line||selected.point<0||selected.point>=line.length){state.selectedPoint=null;return false;}if(line.length<=2){toast("一条绳线至少保留两个点");return true;}pushHistory();line.splice(selected.point,1);state.selectedPoint=null;markDirty();toast("已删除标注点并连接相邻点");return true;}
function resetUnsavedChanges(){ if(!state.sample||!state.dirty||!state.baseline)return;if(!window.confirm("放弃当前图片的全部未保存修改并恢复原始标注吗？"))return;const baseline=state.baseline;state.activeYoyo=cloneYoyo(baseline.activeYoyo);state.backups=(baseline.backups||[]).map(cloneYoyo);state.selectedBackup=-1;state.lines=baseline.lines.map(line=>line.map(point=>point.slice()));state.activeLine=null;state.selectedLine=null;state.drag=null;state.history=[];state.redrawPending=false;syncSelectedYoyo();$("#yda-string-visibility").value=baseline.stringVisibility;$("#yda-review-status").value=baseline.reviewStatus;state.dirty=false;$("#yda-dirty").textContent=state.sample.reviewed?"已核验":"已加载";$("#yda-validation").textContent="";setTool("select");syncReviewButton();syncResetButton();renderCanvas();renderLineList();syncCoordinateInputs();toast("已恢复到保存前的原始标注"); }
canvas.addEventListener("pointerdown",event=>{if(!state.image)return;const point=canvasPoint(event);if(state.tool==="box"||state.tool==="backup-box"){pushHistory();if(state.tool==="backup-box"){state.backups.push({visibility:"visible",not_visible_reason:null,trick_orientation:"horizontal",presentation_orientation:"edge_horizontal",bbox_pixel:[point[0],point[1],point[0]+1,point[1]+1],bbox_review_status:"reviewed"});state.selectedBackup=state.backups.length-1;}else{state.activeYoyo=state.activeYoyo||{};state.activeYoyo.bbox_pixel=[point[0],point[1],point[0]+1,point[1]+1];state.activeYoyo.visibility="visible";}state.drag={type:"drawbox",start:point};syncSelectedYoyo();canvas.setPointerCapture(event.pointerId);markDirty();return;}if(state.tool==="string"){if(state.activeLine===null){if(!state.redrawPending)pushHistory();state.redrawPending=false;state.lines.push([]);state.activeLine=state.lines.length-1;state.selectedLine=state.activeLine;}state.lines[state.activeLine].push(point);$("#yda-finish-line").disabled=false;markDirty();return;}const hit=hitTest(point);if(!hit){state.selectedLine=null;renderCanvas();renderLineList();return;}pushHistory();state.drag={...hit,start:point,original:cloneGeometry()};if(hit.line!==undefined)state.selectedLine=hit.line;canvas.setPointerCapture(event.pointerId);});
canvas.addEventListener("pointermove",event=>{if(!state.drag||!state.image)return;const p=canvasPoint(event),d=state.drag;if(d.type==="drawbox"){const target=selectedYoyo();if(target)target.bbox_pixel=[Math.min(d.start[0],p[0]),Math.min(d.start[1],p[1]),Math.max(d.start[0],p[0]),Math.max(d.start[1],p[1])];}else if(d.type==="point"){state.lines[d.line][d.point]=p;}else if(d.type==="corner"){const target=selectedYoyo(),b=target?.bbox_pixel?.slice();if(!b)return;if(d.corner===0||d.corner===3)b[0]=p[0];else b[2]=p[0];if(d.corner===0||d.corner===1)b[1]=p[1];else b[3]=p[1];target.bbox_pixel=[Math.min(b[0],b[2]),Math.min(b[1],b[3]),Math.max(b[0],b[2]),Math.max(b[1],b[3])];}else if(d.type==="line"){const dx=p[0]-d.start[0],dy=p[1]-d.start[1],w=state.image.naturalWidth,h=state.image.naturalHeight;state.lines[d.line]=d.original.lines[d.line].map(q=>[Math.max(0,Math.min(w,q[0]+dx)),Math.max(0,Math.min(h,q[1]+dy))]);}markDirty();});
canvas.addEventListener("pointerup",()=>{state.drag=null;}); canvas.addEventListener("dblclick",event=>{event.preventDefault();if(state.tool==="string"){const line=state.lines[state.activeLine];if(line?.length>1&&Math.hypot(line.at(-1)[0]-line.at(-2)[0],line.at(-1)[1]-line.at(-2)[1])<4)line.pop();finishLine();return;}if(state.tool==="select"){const point=canvasPoint(event),hit=hitTest(point);if(hit?.type==="line"){pushHistory();state.lines[hit.line].splice(hit.segment,0,point);state.selectedLine=hit.line;markDirty();}}});
canvas.addEventListener("contextmenu",event=>{if(state.tool!=="select"||!state.image)return;const hit=hitTest(canvasPoint(event));if(hit?.type!=="point")return;event.preventDefault();const line=state.lines[hit.line];if(line.length<=2)return toast("一条绳线至少保留两个点");pushHistory();line.splice(hit.point,1);state.selectedLine=hit.line;markDirty();});
canvas.addEventListener("pointerup",event=>{if(state.tool!=="select"||!state.image)return;const point=canvasPoint(event);for(let index=0;index<state.backups.length;index++){const b=state.backups[index]?.bbox_pixel;if(b&&point[0]>=b[0]&&point[0]<=b[2]&&point[1]>=b[1]&&point[1]<=b[3]){selectYoyo(index);return;}}const activeBox=state.activeYoyo?.bbox_pixel;if(activeBox&&point[0]>=activeBox[0]&&point[0]<=activeBox[2]&&point[1]>=activeBox[1]&&point[1]<=activeBox[3]){selectYoyo(-1);return;}const hit=hitTest(point);state.selectedPoint=hit?.type==="point"?{line:hit.line,point:hit.point}:null;if(state.selectedPoint)state.selectedLine=state.selectedPoint.line;canvas.focus({preventScroll:true});renderCanvas();renderLineList();});
canvas.addEventListener("contextmenu",()=>{state.selectedPoint=null;renderCanvas();});
element.querySelectorAll("#yda-tools button").forEach(button=>button.onclick=()=>{if(state.activeLine!==null)finishLine();setTool(button.dataset.tool);});
$("#yda-finish-line").onclick=finishLine; $("#yda-undo").onclick=()=>{const value=state.history.pop();if(value)applyGeometry(value);};
$("#yda-reset").onclick=resetUnsavedChanges;
$("#yda-delete").onclick=()=>{if(state.selectedLine===null)return toast("请先选择一条绳线");pushHistory();state.lines.splice(state.selectedLine,1);state.selectedLine=null;markDirty();};
$("#yda-toggle-annotations").onclick=toggleAnnotations;
$("#yda-clear-box").onclick=()=>{const selected=selectedYoyo();if(!selected)return;pushHistory();selected.bbox_pixel=null;selected.visibility="uncertain";selected.not_visible_reason=null;syncSelectedYoyo();markDirty();};
function deleteSelectedBackup(){if(state.selectedBackup<0||state.selectedBackup>=state.backups.length)return false;pushHistory();state.backups.splice(state.selectedBackup,1);state.selectedBackup=Math.min(state.selectedBackup,state.backups.length-1);syncSelectedYoyo();markDirty();toast("已删除当前备用球");return true;}
$("#yda-delete-backup").onclick=deleteSelectedBackup;
$("#yda-promote-yoyo").onclick=()=>{if(state.selectedBackup<0||state.selectedBackup>=state.backups.length)return;pushHistory();const index=state.selectedBackup;const previous=state.activeYoyo;state.activeYoyo=state.backups[index];state.backups[index]=previous;state.selectedBackup=-1;syncSelectedYoyo();markDirty();toast("已将备用球设为正在使用的球");};
$("#yda-prev-yoyo").onclick=()=>{if(state.selectedBackup===0)selectYoyo(-1);else if(state.selectedBackup>0)selectYoyo(state.selectedBackup-1);};
$("#yda-next-yoyo").onclick=()=>{if(state.backups.length)selectYoyo(state.selectedBackup<0?0:Math.min(state.backups.length-1,state.selectedBackup+1));};
$("#yda-add-line").onclick=()=>startNewLine();
$("#yda-redraw-lines").onclick=()=>{if(state.lines.length&&!window.confirm("清空现有绳线并重新绘制吗？可使用撤销恢复。"))return;pushHistory();state.lines=[];state.activeLine=null;state.selectedLine=null;$("#yda-string-visibility").value="partial";startNewLine(false);markDirty();};
$("#yda-clear-lines").onclick=()=>{pushHistory();state.lines=[];state.activeLine=null;state.selectedLine=null;$("#yda-string-visibility").value="not_visible";markDirty();};
['x1','y1','x2','y2'].forEach(name=>$("#yda-"+name).addEventListener("change",()=>{const values=['x1','y1','x2','y2'].map(key=>Number($("#yda-"+key).value));if(values.every(Number.isFinite)&&selectedYoyo()){pushHistory();selectedYoyo().bbox_pixel=values;markDirty();}}));
$("#yda-yoyo-visibility").addEventListener("change",()=>{const selected=selectedYoyo();if(!selected)return;const visibility=$("#yda-yoyo-visibility").value;if(visibility==="not_visible"){pushHistory();selected.bbox_pixel=null;}else $("#yda-yoyo-not-visible-reason").value="";selected.visibility=visibility;selected.not_visible_reason=visibility==="not_visible"?$("#yda-yoyo-not-visible-reason").value:null;syncYoyoFields();markDirty();});
['yoyo-not-visible-reason','trick-orientation','presentation-orientation','string-visibility','review-status'].forEach(name=>$("#yda-"+name).addEventListener("change",()=>{const selected=selectedYoyo();if(selected){if(name==="trick-orientation"){selected.trick_orientation=$("#yda-trick-orientation").value;syncPresentationOrientation();selected.presentation_orientation=$("#yda-presentation-orientation").value;}if(name==="yoyo-not-visible-reason")selected.not_visible_reason=$("#yda-yoyo-not-visible-reason").value||null;if(name==="presentation-orientation")selected.presentation_orientation=$("#yda-presentation-orientation").value;}state.dirty=true;$("#yda-dirty").textContent="未保存";syncReviewButton();syncResetButton();}));

function installGroups(result, preferredGroup=""){
  temporalSampleCache.clear();
  temporalImageCache.clear();
  state.dataset=result;
  state.dirty=false;
  const groups=result.groups, select=$("#yda-group-select");
  select.replaceChildren();
  for(const group of groups){
    select.add(new Option(group.name+" · f"+group.selected_start_frame+"-"+group.selected_end_frame,group.group_id));
  }
  switchGroup(Math.max(0,groups.findIndex(g=>g.group_id===preferredGroup)),false);
}
function switchGroup(index, selectFirst=true){
  const group=state.dataset.groups[index], select=$("#yda-group-select");
  if(!group)return;
  if(state.dirty&&!window.confirm("当前修改尚未保存，确定切换组吗？")){select.value=state.currentGroup;return;}
  state.dirty=false;
  state.currentGroup=group.group_id;
  state.samples=state.dataset.samples.filter(item=>item.group_id===group.group_id);
  select.value=group.group_id;
  if(!temporal){
    for(const field of ["start","end"]){
      const input=$("#yda-"+field+"-frame");
      input.min=group.selected_start_frame;
      input.max=group.selected_end_frame;
      input.value=group["selected_"+field+"_frame"];
    }
  }
  $("#yda-group-status").textContent="当前 "+group.frame_count+" 帧";
  state.sample=null;
  renderSamples();
  if(temporal)syncGroup();
  if(selectFirst&&state.samples.length)selectSample(state.samples[0].key);
}
function updateSummary(index,summary){
  Object.assign(state.samples[index],summary,{index});
  if(temporal){
    temporalSampleCache.delete(state.samples[index].key);
    const group=state.dataset.groups.find(g=>g.group_id===state.currentGroup);
    group.reviewed_count=state.samples.filter(x=>x.reviewed).length;
    if(!summary.reviewed&&group.selected_sample_keys.includes(summary.key))group.group_review_status="unresolved";
    syncGroup();
  }
  renderSamples();
}
if(grouped){
  $("#yda-group-select").onchange=event=>switchGroup(event.target.selectedIndex);
  $("#yda-sync-save").onclick=()=>saveFrame(true);
}
@@ACTIONS@@

async function saveFrame(propagate){
  if(!state.sample)return;
  if(state.activeLine!==null)finishLine();
  const key=state.sample.key, remaining=state.samples.length-state.current-1;
  if(propagate&&!window.confirm("保存当前标注，并覆盖后续 "+remaining+" 帧吗？"))return;
  const edit={
    active_yoyo:state.activeYoyo,backup_yoyos:state.backups,
    string_visibility:$("#yda-string-visibility").value,string_polylines_pixel:state.lines,
    string_review_status:$("#yda-review-status").value,reviewer:$("#yda-reviewer").value
  };
  const status=$("#yda-validation");
  status.textContent="正在保存...";
  $("#yda-save").disabled=true;
  if(grouped)$("#yda-sync-save").disabled=true;
  try{
    const dataset_path=state.dataset.dataset_path;
    const result=await server[api.save]({dataset_path,sample_key:key,edit,propagate_remaining:propagate});
    state.dirty=false;
    status.textContent="";
    if(propagate||temporal){
      installGroups(await server[api.open]({dataset_path}),state.currentGroup);
      await selectSample(key);
    }else{
      state.sample.annotation=result.annotation;
      state.sample.reviewed=false;
      state.baseline=editorSnapshot();
      $("#yda-dirty").textContent="已保存，待核验";
      updateSummary(state.current,result.summary);
      syncReviewButton();
      syncResetButton();
    }
    toast(propagate?"已同步 "+result.propagated_count+" 帧":"当前标注已保存");
  }catch(error){status.textContent=error?.message||String(error);}
  finally{$("#yda-save").disabled=false;if(grouped)$("#yda-sync-save").disabled=false;}
}
$("#yda-save").onclick=()=>saveFrame(false);
$("#yda-review").onclick=async()=>{if(!state.sample||state.dirty)return;const confirmed=!state.sample.reviewed;$("#yda-review").disabled=true;try{const result=await server[api.review]({dataset_path:state.dataset.dataset_path,sample_key:state.sample.key,reviewer:$("#yda-reviewer").value,confirmed});state.sample={...state.sample,...result};const index=state.samples.findIndex(item=>item.key===state.sample.key);updateSummary(index,result);$("#yda-dirty").textContent=result.reviewed?"已核验":"已取消核验";syncReviewButton();toast(result.reviewed?"已记录为核验完成":"已取消核验");if(result.reviewed&&index<state.samples.length-1)await selectSample(state.samples[index+1].key);}catch(error){toast(`核验状态保存失败：${error?.message||error}`);syncReviewButton();}};
$("#yda-prev").onclick=()=>{if(state.current>0)selectSample(state.samples[state.current-1].key);}; $("#yda-next").onclick=()=>{if(state.current<state.samples.length-1)selectSample(state.samples[state.current+1].key);};
$("#yda-search").addEventListener("input",renderSamples);$("#yda-filter").addEventListener("change",renderSamples);$("#yda-open").onclick=openDataset;
$("#yda-preannotate").onclick=async()=>{const path=$("#yda-dataset-path").value.trim();if(!path)return toast("请先打开数据集");if(state.dirty&&!window.confirm("当前修改尚未保存，确定先运行模型预标注吗？"))return;if(!window.confirm("模型预标注会先备份整个数据集，再覆盖当前标签并全部标记为待审核，确定继续吗？"))return;const button=$("#yda-preannotate");button.disabled=true;$("#yda-status").textContent="正在备份并运行模型预标注...";try{const result=await server.ui_preannotate_dataset({dataset_path:path});const refreshed=await server[api.open]({dataset_path:path});installDataset(refreshed);$("#yda-status").textContent=`预标注${result.status==="completed"?"完成":"部分完成"}：${result.processed_count}/${result.label_count}，备份 ${result.backup_path}`;await selectSample(state.samples[0].key);toast(result.failure_count?`完成，${result.failure_count} 条失败`:`已完成 ${result.processed_count} 条预标注`);}catch(error){$("#yda-status").textContent="模型预标注失败";toast(error?.message||String(error));}finally{button.disabled=false;}};
$("#yda-dataset-select").addEventListener("change",event=>{datasetChoiceSerial++;$("#yda-dataset-path").value=event.target.value;});
$("#yda-dataset-path").addEventListener("input",()=>{datasetChoiceSerial++;});
["focus","pointerdown"].forEach(name=>$("#yda-dataset-select").addEventListener(name,()=>refreshDatasetOptions().catch(error=>toast(`刷新数据集失败：${error?.message||error}`))));
viewport.addEventListener("pointermove",event=>{zoomAnchor={x:event.clientX,y:event.clientY};});
$("#yda-zoom").addEventListener("input",event=>setZoom(Number(event.target.value)));
viewport.addEventListener("wheel",event=>{if(!state.image)return;event.preventDefault();event.stopPropagation();setZoom(state.zoom*100+(event.deltaY<0?10:-10),{x:event.clientX,y:event.clientY});},{passive:false,capture:true});
new ResizeObserver(()=>renderCanvas()).observe($("#yda-viewport"));
element.addEventListener("keydown",event=>{if(event.key!=="Delete"||event.target.matches("input,select,textarea"))return;if(deleteSelectedBackup()||deleteSelectedPoint())event.preventDefault();});
element.addEventListener("keydown",event=>{if(event.target.matches("input,select,textarea"))return;if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='s'){event.preventDefault();$("#yda-save").click();return;}if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='z'){event.preventDefault();$("#yda-undo").click();return;}if(event.key.toLowerCase()==='h'){event.preventDefault();toggleAnnotations();}if(event.key==='ArrowLeft'){event.preventDefault();$("#yda-prev").click();}if(event.key==='ArrowRight'){event.preventDefault();$("#yda-next").click();}});
(async()=>{try{const datasets=await refreshDatasetOptions();if(datasets.length&&datasetChoiceSerial===0&&datasetOpenSerial===0&&!$("#yda-dataset-path").value.trim()){$("#yda-dataset-path").value=datasets[0].path;syncDatasetChoice(datasets[0].path);await openDataset();}}catch(error){toast(`扫描失败：${error?.message||error}`);}})();
"""


SEQUENCE = r"""
<section class="yda__sequence-bar" aria-label="连续帧区间">
    <label>连续组<select id="yda-group-select"></select></label>
@@RANGE@@
    <output id="yda-group-status">选择连续组后确认标注范围</output>
  </section>
"""

RANGE = r"""
<label>起点帧<input id="yda-start-frame" type="number" step="1"></label>
    <label>结束帧<input id="yda-end-frame" type="number" step="1"></label>
    <button class="yda__button yda__button--primary" id="yda-confirm-range" type="button">确认区间</button>
"""

DASHBOARD = r"""
<section class="yda__group-dashboard" aria-label="Temporal 组管理">
        <output id="yda-group-progress">组进度</output>
        <div class="yda__group-actions">
          <button class="yda__button" id="yda-prev-group" type="button">上一组</button>
          <button class="yda__button" id="yda-next-group" type="button">下一组</button>
          <button class="yda__button yda__button--primary" id="yda-review-group" type="button">确认本组可用</button>
        </div>
      </section>
"""

GROUP_CSS = r"""
.yda__sequence-bar { align-items:end; background:#eef3ef; border-bottom:1px solid var(--line); display:grid; gap:8px; grid-template-columns:minmax(180px,1fr) 110px 110px auto minmax(220px,1.4fr); padding:9px 12px; }
.yda__sequence-bar output { align-self:center; color:var(--muted); font-size:11px; overflow-wrap:anywhere; }
.yda__record-actions { grid-template-columns:1fr 1fr 1fr; }
.yda__sync-save { background:#eef3ef!important; border-color:#8eaa99!important; color:#245943!important; }
@media (max-width:820px) { .yda__sequence-bar { grid-template-columns:1fr 1fr; } .yda__sequence-bar label:first-child,.yda__sequence-bar output { grid-column:1/-1; } }
"""

TEMPORAL_CSS = r"""
.yda__group-dashboard { background:#f4f8f4; border-top:1px solid var(--line); display:grid; gap:7px; padding:9px 10px 10px; }
.yda__sidebar { grid-template-rows:auto auto minmax(0,1fr) auto; }
.yda__group-dashboard output { color:var(--muted); font-size:11px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.yda__group-actions { display:grid; gap:6px; grid-template-columns:1fr 1fr; }
.yda__group-actions .yda__button--primary { grid-column:1/-1; }
.yda__group-actions .yda__button { min-height:32px; padding:6px 7px; }
.yda__sample-list button.is-discarded { opacity:.58; }
.yda__sample-list button.is-discarded::after { color:var(--muted); content:'未保留'; float:right; font-size:10px; }
@media (max-width:820px) { .yda__group-actions { grid-template-columns:1fr 1fr; } }
"""

RANGE_ACTION = r"""
$("#yda-confirm-range").onclick=async()=>{if(!state.dataset||!state.currentGroup)return;if(state.dirty)return toast("请先保存当前修改");const start=Number($("#yda-start-frame").value),end=Number($("#yda-end-frame").value);if(!Number.isInteger(start)||!Number.isInteger(end))return toast("起点帧和结束帧必须是整数");if(!window.confirm(`确认将当前连续组保留为 f${start} 到 f${end} 吗？范围外帧会从连续组元数据中移除。`))return;$("#yda-confirm-range").disabled=true;try{const refreshed=await server.ui_select_consecutive_group_range({dataset_path:state.dataset.dataset_path,group_id:state.currentGroup,start_frame:start,end_frame:end});installGroups(refreshed,state.currentGroup);await selectSample(state.samples[0].key);toast(`已保留 ${state.samples.length} 帧`);}catch(error){toast(`区间保存失败：${error?.message||error}`);}finally{$("#yda-confirm-range").disabled=false;}};
"""

TEMPORAL_ACTIONS = r"""
function syncGroup(){const groups=state.dataset?.groups||[],index=groups.findIndex(item=>item.group_id===state.currentGroup),group=index>=0?groups[index]:null;if(!group)return;const selected=group.selected_frame_count,total=group.frame_count,progress=group.group_review_status==="confirmed"?"组已确认":`${group.reviewed_count}/${total} 帧单独核验`;$("#yda-group-progress").textContent=`第 ${index+1}/${groups.length} 组 · 已选 ${selected}/${total} 帧 · ${progress}`;$("#yda-prev-group").disabled=index<=0;$("#yda-next-group").disabled=index<0||index>=groups.length-1;const button=$("#yda-review-group"),done=group.group_review_status==="confirmed";button.textContent=done?"取消组确认":"确认本组可用";button.classList.toggle("is-reviewed",done);button.disabled=!group||state.dirty;}
$("#yda-prev-group").onclick=()=>{const index=(state.dataset?.groups||[]).findIndex(item=>item.group_id===state.currentGroup);switchGroup(index-1);};
$("#yda-next-group").onclick=()=>{const index=(state.dataset?.groups||[]).findIndex(item=>item.group_id===state.currentGroup);switchGroup(index+1);};
$("#yda-review-group").onclick=async()=>{if(!state.dataset||!state.currentGroup||state.dirty)return;const group=state.dataset.groups.find(item=>item.group_id===state.currentGroup),confirmed=group.group_review_status!=="confirmed";if(confirmed&&group.reviewed_count<group.minimum_selected_frames)return toast("本组至少需要 "+group.minimum_selected_frames+" 张人工核验完成的帧");if(!window.confirm(`${confirmed?"确认":"取消"}本组可用吗？`))return;const button=$("#yda-review-group");button.disabled=true;try{const currentKey=state.sample?.key;const result=await server.ui_set_temporal_group_reviewed({dataset_path:state.dataset.dataset_path,group_id:state.currentGroup,reviewer:$("#yda-reviewer").value,confirmed});installGroups(result,state.currentGroup);syncGroup();if(currentKey)selectSample(currentKey);const updated=result.groups.find(item=>item.group_id===state.currentGroup);toast(confirmed?`本组已确认，自动选中 ${updated?.selected_frame_count||0} 张已核验帧`:"已取消本组确认");}catch(error){toast(`组级审核失败：${error?.message||error}`);}finally{button.disabled=false;syncGroup();}};
"""


def annotation_editor(mode: str, *, list_datasets, open_dataset, load, save, review, group_action=None) -> dict:
    from workbench.preannotation import ui_preannotate_dataset

    grouped = mode != "dataset"
    temporal = mode == "temporal"
    prefix, title = {
        "dataset": ("yda", "数据标注"),
        "consecutive": ("yca", "连续帧标注"),
        "temporal": ("yta", "Temporal 组标注"),
    }[mode]
    handlers = dict(list=list_datasets, open=open_dataset, load=load, save=save, review=review)
    config = {"mode": mode, "api": {name: fn.__name__ for name, fn in handlers.items()}}
    sync = '<button type="button" class="yda__button yda__sync-save" id="yda-sync-save">同步后续帧</button>'
    html = (DATASET_ANNOTATION_HTML.replace("@@TITLE@@", title)
            .replace("@@SEQUENCE@@", SEQUENCE if grouped else "")
            .replace("@@RANGE@@", RANGE if mode == "consecutive" else "")
            .replace("@@DASHBOARD@@", DASHBOARD if temporal else "")
            .replace("@@SYNC@@", sync if grouped else ""))
    css = DATASET_ANNOTATION_CSS + (GROUP_CSS if grouped else "") + (TEMPORAL_CSS if temporal else "")
    actions = {"dataset": "", "consecutive": RANGE_ACTION, "temporal": TEMPORAL_ACTIONS}
    js = DATASET_ANNOTATION_JS.replace("@@CONFIG@@", json.dumps(config)).replace("@@ACTIONS@@", actions[mode])
    functions = [*handlers.values(), ui_preannotate_dataset]
    if group_action:
        functions.append(group_action)
    return {
        "value": html.replace("yda", prefix),
        "css_template": css.replace("yda", prefix),
        "js_on_load": js.replace("yda", prefix),
        "apply_default_css": False,
        "container": False,
        "padding": False,
        "server_functions": threaded_server_functions(functions),
    }
