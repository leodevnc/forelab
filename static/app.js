'use strict';
const $ = id => document.getElementById(id);
const chart = new ForecastChart($('plot'));
const params = ['context','horizon','lr','epochs','batch'];
const metricNames = {
  mae:'평균 절대 오차입니다. 예측값이 실제값에서 평균적으로 얼마나 벗어났는지 나타냅니다.',
  rmse:'평균 제곱근 오차입니다. 큰 오차에 더 많은 가중치를 줍니다.',
  mape:'평균 절대 백분율 오차입니다. 실제값이 0인 시점은 제외하며, 모두 0이면 계산하지 않습니다.'
};
const defaults = {context:96,horizon:24,lr:0.0001,epochs:3,batch:32};
let record, sourceId, file, mode='future', busy=false, jobId, toastTimer;
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function num(n, places=2) {
  if (n == null) return '—';
  const a=Math.abs(n);
  if (a>=1e6 || (a>0 && a<0.01)) return n.toExponential(2);
  return n.toLocaleString('en-US',{minimumFractionDigits:places,maximumFractionDigits:places});
}
function showError(message='') {
  $('form-error').textContent = message;
  $('form-error').hidden = !message;
}
function toast(message) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').hidden = false;
  toastTimer=setTimeout(()=>$('toast').hidden=true,3500);
}
async function api(path, options={}) {
  let result;
  try {
    result=await fetch('/api/'+path,{...options,headers:{'X-Forelab':'local'}});
    $('local').hidden=false;
  } catch {
    $('local').hidden=true;
    throw Error('서버에 연결할 수 없습니다. Forelab.command를 실행해 주세요.');
  }
  if (result.status===204) return;
  const data=await result.json().catch(()=>({}));
  if (!result.ok) throw Error(data.error || '요청을 처리할 수 없습니다.');
  return data;
}
function modal(title,html) {
  $('modal-title').textContent=title;
  $('content').innerHTML=html;
  $('dialog').showModal();
  $('dialog').scrollTop=0;
}
const closeModal=()=>$('dialog').close();
$('close').onclick=closeModal;
$('dialog').onclick=e=>{
  if (e.target!==$('dialog')) return;
  const r=e.target.getBoundingClientRect();
  if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) closeModal();
};
function tooltip(button) {
  const tip=$('hint-tip'), r=button.getBoundingClientRect();
  tip.textContent=button.dataset.tip;
  tip.hidden=false;
  tip.style.left=Math.max(8,Math.min(innerWidth-tip.offsetWidth-8, r.x - tip.offsetWidth/2 + 8))+'px';
  tip.style.top=(r.y>tip.offsetHeight+10?r.y-tip.offsetHeight-8:r.bottom+8)+'px';
}
function bindTips() {
  for (const btn of document.querySelectorAll('.hint')) {
    btn.onmouseenter=btn.onfocus=btn.onclick=()=>tooltip(btn);
    btn.onmouseleave=btn.onblur=()=>{$('hint-tip').hidden=true;};
  }
}
window.addEventListener('scroll',()=>$('hint-tip').hidden=true);
function setParams(values) {
  for (const key of params) $(key).value=values[key];
}
function changed() {
  return record?.params && params.some(key=>Number($(key).value)!==record.params[key]);
}
function caption() {
  if (!record) return;
  const d=record.data, h=record.params?.horizon;
  let info=d.target+' · '+(d.frequency ? d.frequency+' 간격' : '열 선택 확인');
  if (h) {
    const [,multiple,unit]=d.frequency.match(/^(\d+)(.+)$/) || [null,1,'스텝'];
    info+=' · '+(mode==='future'?'향후 ':'마지막 ')+(Number(multiple)*h)+unit;
    if (changed()) info+='  (이전 설정 결과)';
  } else if (d.frequency) info+=' · 최근 '+Math.min(200,d.rows)+'개 관측값';
  $('chart-caption').textContent=info;
}
function validate() {
  if (!record) return;
  const minimum=+($('context').value)+2*$('horizon').value;
  const warning=record.warning || (minimum>record.data.rows ?
    '이 설정에는 '+minimum+'행이 필요합니다. 입력 길이나 예측 길이를 줄이세요.' : '');
  showError(warning);
  $('run').disabled=busy || !!warning;
  caption();
}
function renderScores() {
  const scores=record.scores;
  $('detail').hidden=!scores;
  if (!scores) {
    $('scores').innerHTML='<div style="grid-column:1/-1" class="subtitle">실험을 실행하면 마지막 예측 길이만큼의 실제값과 두 모델의 예측값을 비교합니다.</div>';
    return;
  }
  $('scores').innerHTML=Object.entries(metricNames).map(([key,tip])=>{
    const base=scores.base[key],tuned=scores.tuned[key];
    const format=n=>num(n)+(key==='mape' && n!=null ? '%' : '');
    const delta=base>0 ? (tuned-base)*100/base : null;
    const change=delta!=null && Math.abs(delta)>=.05 ?
      `<span class="delta ${delta>0?'bad':''}" aria-label="기본 모델 대비 오차 ${delta>0?'증가':'감소'} ${num(Math.abs(delta),1)}%">${icon(delta>0?'up':'down')}${num(Math.abs(delta),1)}%</span>`:'';
    return `<div class="score"><div class="score-name">${key.toUpperCase()}<button class="hint" data-tip="${tip}" aria-label="${key.toUpperCase()} 설명">${icon('info')}</button></div>
      <div class="align"><strong>${format(tuned)}</strong>${change}</div><small>기본 모델&nbsp; ${format(base)}</small></div>`;
  }).join('');
}
function setMode(next) {
  mode=next;
  for (const el of document.querySelectorAll('[data-mode]')) el.setAttribute('aria-pressed',el.dataset.mode===mode);
  caption();
  chart.set(record,mode);
}
function render(data) {
  record=data;
  const d=data.data;
  $('filename').textContent=d.name;
  $('sample-tag').hidden=!d.sample;
  $('file-details').textContent=num(d.rows,0)+'행'+(d.frequency?' · '+d.frequency+' 간격':'');
  $('time').replaceChildren(new Option('행 번호',''), ...d.columns.map(c=>new Option(c,c)));
  $('target').replaceChildren(...d.columns.map(c=>new Option(c,c)));
  $('time').value=d.time;
  $('target').value=d.target;
  if (data.params) setParams(data.params);
  $('mode').hidden=!data.id;
  $('chart-title').textContent=data.id?'예측 결과':'데이터 미리보기';
  $('export').disabled=!data.id;
  for (const kind of ['csv','json','head']) $(kind).href='/api/runs/'+data.id+'/download/'+kind;
  setMode('future');
  renderScores();
  bindTips();
  validate();
}
function setBusy(value,training=false) {
  busy=value;
  for (const id of ['fields','reset','new-run']) $(id).disabled=value;
  $('run').hidden=training;
  $('cancel').hidden=$('progress').hidden=!training;
  $('cancel').disabled=training;
  validate();
}
async function load(id) {
  const data=await api('runs/'+id);
  file=null; sourceId=id;
  render(data);
  $('fields').disabled=busy;
}
function formData(upload, select=true) {
  const form=new FormData();
  if (upload) form.set('file',upload); else form.set('source',sourceId);
  if (select) for (const key of ['time','target',...params]) form.set(key,$(key).value);
  return form;
}
async function inspect(upload,select) {
  if (busy) return;
  const body=formData(upload,select);
  setBusy(true);
  try {
    if (upload && upload.size>10*1024*1024) throw Error('10MB 이하의 파일을 선택하세요.');
    const data=await api('inspect',{method:'POST',body});
    file=upload;
    if (!select && +$('context').value + 2*$('horizon').value > data.data.rows && data.data.rows>=18) {
      const h=Math.max(1,Math.min(+$('horizon').value,Math.floor((data.data.rows-16)/3)));
      $('horizon').value=h;
      $('context').value=Math.min(+$('context').value,data.data.rows-2*h- Math.floor((data.data.rows-16-2*h)/3));
      toast('데이터 길이에 맞춰 입력 길이와 예측 길이를 줄였습니다.');
    }
    render(data);
  } catch (error) {
    $('time').value=record.data.time;
    $('target').value=record.data.target;
    toast(error.message);
  } finally {setBusy(false);}
}
for (const key of ['time','target']) $(key).onchange=()=>inspect(file,true);
for (const key of params) $(key).oninput=validate;
for (const btn of document.querySelectorAll('[data-step]')) btn.onclick=()=>{
  const input=$(btn.dataset.for), delta=+btn.dataset.step;
  if (input.id==='lr') {
    const rates=[.000001,.000002,.000005,.00001,.00002,.00005,.0001,.0002,.0005,.001];
    input.value=delta>0 ? rates.find(n=>n>+input.value) ?? rates.at(-1) : rates.reverse().find(n=>n<+input.value) ?? rates.at(-1);
  } else input.value=Math.min(+input.max,Math.max(+input.min,+input.value+delta));
  validate();
};
$('reset').onclick=()=>{setParams(defaults);validate();toast('학습 설정을 기본값으로 되돌렸습니다.');};
for (const btn of document.querySelectorAll('[data-mode]')) btn.onclick=()=>setMode(btn.dataset.mode);

function showProgress(job) {
  jobId=job.id;
  $('work-text').textContent=job.message;
  $('pct').textContent=job.percent+'%';
  document.querySelector('progress').value=job.percent;
}
async function watch(job) {
  const uid=job.id;
  $('cancel').disabled=false;
  while (job.state==='running' && job.id===uid) {
    showProgress(job);
    await new Promise(resolve=>setTimeout(resolve,230));
    job=await api('job');
  }
  if (job.id===uid && job.state==='error') throw Error(job.message);
  if (job.id===uid && job.state==='cancelled') {toast(job.message);return;}
  await load(uid);
  if (location.hash==='#history') await refreshHistory();
  else if (matchMedia('(max-width:900px)').matches) window.scrollTo({top:0,behavior:'smooth'});
  toast('실험이 완료되어 로컬에 저장했습니다.');
}
$('settings').onsubmit=async e=>{
  e.preventDefault();
  if (busy) return;
  const body=formData(file);
  setBusy(true,true);
  showProgress({message:'실험 준비 중',percent:0});
  let error;
  try {await watch(await api('runs',{method:'POST',body}));}
  catch (e) {error=e.message;}
  finally {setBusy(false);if (error) showError(error);}
};
$('cancel').onclick=async()=>{
  $('cancel').disabled=true;
  try {if (jobId) await api('job/'+jobId+'/cancel',{method:'POST'});}
  catch(e){toast(e.message);}
};
function toggleExport(open) {
  $('export-menu').hidden=!open;
  $('export').setAttribute('aria-expanded',open);
}
$('export').onclick=()=>toggleExport($('export-menu').hidden);
document.addEventListener('click',e=>{
  if (!e.target.closest('#export')) toggleExport(false);
  if (!e.target.closest('.hint')) $('hint-tip').hidden=true;
});
function zoom(on) {
  document.body.classList.toggle('expanded',on);
  $('expand').innerHTML=icon(on?'shrink':'expand');
  $('expand').title=on?'차트 축소':'차트 확대';
  $('expand').setAttribute('aria-label',$('expand').title);
  $('settings').inert=$('scores').parentElement.inert=document.querySelector('.topbar').inert=document.querySelector('.page-title').inert=on;
}
$('expand').onclick=()=>zoom(!document.body.classList.contains('expanded'));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape') {zoom(false);toggleExport(false);$('hint-tip').hidden=true;}
});
const sampleLink='<a href="/api/runs/sample/download/data" class="link" download>'+icon('download')+'샘플 CSV 다운로드</a>';
$('upload').onclick=()=>{
  modal('데이터 불러오기',`<button class="drop" id="drop">${icon('upload')}파일 선택 또는 여기에 끌어놓기<span>CSV, TSV · 최대 10MB · UTF-8 또는 CP949</span></button>
  <p class="caption">첫 행에 열 이름을 넣고, 일정한 간격의 날짜와 숫자 값을 준비하세요. 시간 열이 없으면 행 번호로 예측합니다.</p>
  <div class="align">${sampleLink}<button class="outline" id="sample">샘플 사용</button></div>`);
  const drop=$('drop');
  drop.onclick=()=>$('picker').click();
  drop.ondragover=e=>{e.preventDefault();drop.classList.add('drag');};
  drop.ondragleave=()=>drop.classList.remove('drag');
  drop.ondrop=e=>{
    e.preventDefault();
    if(e.dataTransfer.files.length) {closeModal();inspect(e.dataTransfer.files[0],false);}
  };
  $('sample').onclick=async()=>{
    closeModal();
    try {await load('sample');} catch(e){toast(e.message);}
  };
};
$('picker').onchange=e=>{
  if(e.target.files.length) {closeModal();inspect(e.target.files[0],false);}
  e.target.value='';
};
$('file-info').onclick=()=>{
  const d=record.data;
  modal(d.name,`<p>${num(d.rows,0)}행 · ${d.columns.length}개 열 · 첫 ${d.preview.length}행 미리보기</p>
    <div class="table-wrap"><table><thead><tr>${d.columns.map(k=>'<th>'+esc(k)+'</th>').join('')}</tr></thead>
    <tbody>${d.preview.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>
    ${d.frequency?`<p class="caption">${esc(d.start)} ~ ${esc(d.end)} · ${esc(d.frequency)} 간격</p>`:''}
    <div class="align">${d.sample?sampleLink:''}<button class="outline" id="replace">파일 변경</button></div>`);
  $('replace').onclick=()=>{closeModal();$('upload').click();};
};
$('help').onclick=()=>modal('사용 가이드',`
  <p><b>1. 시계열 데이터 선택</b><br>샘플로 시작하거나 CSV를 불러오세요. 시간 열과 숫자 열 하나를 고릅니다. 시간 열을 지정하면 시간순으로 정렬합니다.</p>
  <p><b>2. 예측 길이와 학습 설정 조절</b><br>한 스텝은 데이터의 한 행입니다. 입력 길이와 예측 길이의 두 배를 합한 만큼의 행이 필요합니다. 학습률 또는 에포크를 하나씩 바꿔 보세요.</p>
  <p><b>3. 실행하고 오차 비교</b><br>마지막 예측 구간은 학습에서 빼고 검증합니다. 오차가 작을수록 좋습니다. 미래 예측은 최신 관측값까지 입력해 계산합니다. 색칠된 범위는 모델이 추정한 10~90번째 백분위수입니다.</p>
  <p><b>4. 결과 다시 사용</b><br>실험 기록에서 설정과 결과를 다시 열 수 있습니다. 원본 파일, 설정, 예측값과 학습한 출력층은 이 컴퓨터의 local/runs 폴더에만 저장됩니다.</p>
  <div class="align">${sampleLink}</div>`);
$('model').onclick=()=>modal('Chronos-Bolt Tiny',`<p>Amazon의 시계열 파운데이션 모델입니다. 이 컴퓨터의 CPU에서 한 번에 하나의 시계열을 예측합니다.</p>
  <p><b>파인튜닝 범위</b><br>전체 약 865만 개의 파라미터 중 예측 출력층 약 100만 개만 학습합니다. 실험은 매번 원본 모델에서 시작합니다.</p>
  <p><b>예측 방식</b><br>과거 16~2,048개 관측값을 입력해 최대 64개 시점을 예측합니다. 차트의 선은 중앙값이며 예측 범위에 실제값이 들어올 확률은 보장되지 않습니다.</p>
  <p class="caption">amazon/chronos-bolt-tiny · Apache License 2.0</p>`);
$('detail').onclick=()=>{
  const {params:p,losses,windows,seconds,history}=record;
  const high=Math.max(...losses), low=Math.min(...losses);
  const pts=losses.map((n,i)=>[losses.length>1?12+i*376/(losses.length-1):200,high===low?42:12+(high-n)/(high-low)*66]);
  modal('학습 상세',`
    <p><b>출력층 파인튜닝</b><br>입력 ${p.context}스텝 · 예측 ${p.horizon}스텝 · 학습 구간 ${windows}개<br>학습률 ${p.lr} · 배치 크기 ${p.batch} · ${p.epochs} 에포크 · ${seconds}초</p>
    <p><b>검증 기간</b><br>${esc(history.labels.at(-p.horizon))} ~ ${esc(history.labels.at(-1))}</p>
    <p><b>에포크별 학습 손실</b><br>처음 ${num(losses[0],4)} · 마지막 ${num(losses.at(-1),4)}</p>
    <svg class="loss-chart" viewBox="0 0 400 111">
      <path d="M12 12H388 M12 45H388 M12 78H388" stroke="#e2e5ee" stroke-dasharray="4 4"/>
      <path d="${curve(pts)}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
      ${pts.map(([x,y],i)=>`<circle cx="${x}" cy="${y}" r="3.5" fill="var(--accent)"><title>${i+1} 에포크 · ${num(losses[i],4)}</title></circle>${i%Math.ceil(losses.length/10)===0?`<text x="${x}" y="103" text-anchor="middle">${i+1}</text>`:''}`).join('')}
    </svg><p class="caption">정규화된 타깃의 분위수 손실입니다. 예측 길이가 같은 실험끼리 비교하세요.</p>`);
};
function stamp(created) {
  return created.slice(0,19).replace('T',' ').replaceAll('-','.');
}
async function refreshHistory() {
  const runs=await api('runs');
  $('count').textContent=runs.length;
  $('records').innerHTML=runs.length?`<table>
    <thead><tr><th>데이터셋 / 실행 시각</th><th>예측 대상</th><th>입력 / 예측</th><th>학습률</th><th>에포크</th><th>배치</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>관리</th></tr></thead>
    <tbody>${runs.map(({id,created,data:d,params:p,scores:{tuned:t}})=>`
      <tr><td><b>${esc(d.name)}</b><span class="sub">${stamp(created)}</span></td><td>${esc(d.target)}</td><td>${p.context} / ${p.horizon}</td><td>${p.lr}</td><td>${p.epochs}</td><td>${p.batch}</td>
      <td>${num(t.mae)}</td><td>${num(t.rmse)}</td><td>${t.mape==null?'—':num(t.mape)+'%'}</td>
      <td><div class="align"><button class="link" data-load="${id}">불러오기</button><button class="icon-btn" data-delete="${id}" aria-label="기록 삭제">${icon('trash')}</button></div></td></tr>`).join('')}</tbody></table>`
    :`<div class="empty">${icon('history')}<b>아직 실행한 실험이 없습니다</b>실험을 실행하면 설정과 검증 성능이 여기에 저장됩니다.</div>`;
  document.querySelectorAll('[data-load]').forEach(b=>b.onclick=()=>openLab(b.dataset.load));
  document.querySelectorAll('[data-delete]').forEach(b=>b.onclick=()=>{
    const id=b.dataset.delete, item=runs.find(r=>r.id===id);
    if (busy) return toast('진행 중인 실험이 끝난 후에 삭제하세요.');
    modal('실험 기록 삭제',`<p><b>${esc(item.data.name)} · ${stamp(item.created)}</b></p>
      <p>이 실험에 저장된 데이터 사본, 학습한 출력층과 결과를 삭제합니다. 원본 파일은 유지됩니다.</p>
      <div class="align"><button class="outline" id="no">취소</button><button class="primary danger" id="yes">삭제</button></div>`);
    $('no').onclick=closeModal;
    $('yes').onclick=async()=>{
      closeModal();
      try {
        await api('runs/'+id,{method:'DELETE'});
        if (sourceId===id) await load('sample');
        await refreshHistory();
        toast('실험 기록을 삭제했습니다.');
      } catch (e){toast(e.message);}
    };
  });
}
async function openLab(id) {
  if (busy) return toast('진행 중인 실험이 끝난 후에 불러오세요.');
  try {await load(id);location.hash='lab';}
  catch(e){toast(e.message);}
}
$('new-run').onclick=()=>openLab('sample');
function navigate() {
  const history=location.hash==='#history';
  $('lab').hidden=history;
  $('history').hidden=!history;
  $('history-link').removeAttribute('aria-current');
  $('lab-link').removeAttribute('aria-current');
  $(history?'history-link':'lab-link').setAttribute('aria-current','page');
  if (history) refreshHistory().catch(e=>toast(e.message));
  zoom(false);
  window.scrollTo(0,0);
}
window.onhashchange=navigate;
async function start() {
  navigate();
  try {
    const [runs,job]=await Promise.all([api('runs'),api('job')]);
    await load(runs[0]?.id || 'sample');
    if (job.state==='running') {
      setBusy(true,true);
      try {await watch(job);}
      finally {setBusy(false);}
    }
  } catch (e){showError(e.message);}
}
start();
