'use strict';
const $ = id => document.getElementById(id);
const chart = new ForecastChart($('plot'));
const params = ['context','horizon','lr','epochs','batch'];
const metricNames = {
  mae:'Mean absolute error. The average distance between predictions and actual values, in the original units.',
  rmse:'Root mean squared error. Larger errors have a greater influence on this score.',
  mape:'Mean absolute percentage error. Forelab skips zero actual values and shows a dash if all actual values are zero.'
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
    throw Error('Cannot reach the local server. Run Forelab.command to start it.');
  }
  if (result.status===204) return;
  const data=await result.json().catch(()=>({}));
  if (!result.ok) throw Error(data.error || 'Unable to process the request.');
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
function count(n,unit) {
  return num(n,0)+' '+unit+(n===1?'':'s');
}
function intervalLabel(frequency) {
  const labels={'1 row':'Row order','1 hour':'Hourly','1 day':'Daily','1 week':'Weekly','1 month':'Monthly'};
  return labels[frequency] || 'Every '+frequency;
}
function caption() {
  if (!record) return;
  const d=record.data, h=record.params?.horizon;
  let info=d.target+' · '+(d.frequency ? intervalLabel(d.frequency) : 'Check column selection');
  if (h) {
    const [,multiple,unit]=d.frequency?.match(/^(\d+) ([a-z]+?)s?$/) || [null,1,'step'];
    info+=' · '+(mode==='future'?'Next ':'Last ')+count(Number(multiple)*h,unit);
    if (changed()) info+=' (previous settings)';
  } else if (d.frequency) info+=' · Last '+count(Math.min(200,d.rows),'observation');
  $('chart-caption').textContent=info;
}
function validate() {
  if (!record) return;
  const minimum=+($('context').value)+2*$('horizon').value;
  const warning=record.warning || (minimum>record.data.rows ?
    'These settings require '+count(minimum,'row')+'. Reduce the context length or horizon.' : '');
  showError(warning);
  $('run').disabled=busy || !!warning;
  caption();
}
function renderScores() {
  const scores=record.scores;
  $('detail').hidden=!scores;
  if (!scores) {
    $('scores').innerHTML='<div style="grid-column:1/-1" class="subtitle">Run an experiment to compare both models against the last observations in your dataset.</div>';
    return;
  }
  $('scores').innerHTML=Object.entries(metricNames).map(([key,tip])=>{
    const base=scores.base[key],tuned=scores.tuned[key];
    const format=n=>num(n)+(key==='mape' && n!=null ? '%' : '');
    const delta=base>0 ? (tuned-base)*100/base : null;
    const change=delta!=null && Math.abs(delta)>=.05 ?
      `<span class="delta ${delta>0?'bad':''}" aria-label="Error ${num(Math.abs(delta),1)}% ${delta>0?'higher':'lower'} than the base model">${icon(delta>0?'up':'down')}${num(Math.abs(delta),1)}%</span>`:'';
    return `<div class="score"><div class="score-name">${key.toUpperCase()}<button class="hint" data-tip="${tip}" aria-label="About ${key.toUpperCase()}">${icon('info')}</button></div>
      <div class="align"><strong>${format(tuned)}</strong>${change}</div><small>Base<span class="wide"> model</span> ${format(base)}</small></div>`;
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
  $('file-details').textContent=count(d.rows,'row')+(d.frequency?' · '+intervalLabel(d.frequency):'');
  $('time').replaceChildren(new Option('Row number',''), ...d.columns.map(c=>new Option(c,c)));
  $('target').replaceChildren(...d.columns.map(c=>new Option(c,c)));
  $('time').value=d.time;
  $('target').value=d.target;
  if (data.params) setParams(data.params);
  $('mode').hidden=!data.id;
  $('chart-title').textContent=data.id?'Predictions':'Data preview';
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
    if (upload && upload.size>10*1024*1024) throw Error('Choose a file up to 10 MB.');
    const data=await api('inspect',{method:'POST',body});
    file=upload;
    if (!select && +$('context').value + 2*$('horizon').value > data.data.rows && data.data.rows>=18) {
      const h=Math.max(1,Math.min(+$('horizon').value,Math.floor((data.data.rows-16)/3)));
      $('horizon').value=h;
      $('context').value=Math.min(+$('context').value,data.data.rows-2*h- Math.floor((data.data.rows-16-2*h)/3));
      toast('Adjusted the context length and horizon to fit your data.');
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
$('reset').onclick=()=>{setParams(defaults);validate();toast('Restored default settings.');};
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
  toast('Experiment complete. Results saved locally.');
}
$('settings').onsubmit=async e=>{
  e.preventDefault();
  if (busy) return;
  const body=formData(file);
  setBusy(true,true);
  showProgress({message:'Preparing experiment',percent:0});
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
  $('expand').title=on?'Restore chart size':'Expand chart';
  $('expand').setAttribute('aria-label',$('expand').title);
  $('settings').inert=$('scores').parentElement.inert=document.querySelector('.topbar').inert=document.querySelector('.page-title').inert=on;
}
$('expand').onclick=()=>zoom(!document.body.classList.contains('expanded'));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape') {zoom(false);toggleExport(false);$('hint-tip').hidden=true;}
});
const sampleLink='<a href="/api/runs/sample/download/data" class="link" download>'+icon('download')+'Download sample CSV</a>';
$('upload').onclick=()=>{
  modal('Import data',`<button class="drop" id="drop">${icon('upload')}Choose a file or drop it here<span>CSV or TSV · Up to 10 MB · UTF-8 or CP949</span></button>
  <p class="caption">Include column names in the first row and one numeric value per time step. Use evenly spaced timestamps or select Row number to keep the file order.</p>
  <div class="align">${sampleLink}<button class="outline" id="sample">Use sample</button></div>`);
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
  modal(d.name,`<p>${count(d.rows,'row')} · ${count(d.columns.length,'column')} · Showing the first ${count(d.preview.length,'row')}</p>
    <div class="table-wrap"><table><thead><tr>${d.columns.map(k=>'<th>'+esc(k)+'</th>').join('')}</tr></thead>
    <tbody>${d.preview.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>
    ${d.frequency?`<p class="caption">${esc(d.start)} to ${esc(d.end)} · ${esc(intervalLabel(d.frequency))}</p>`:''}
    <div class="align">${d.sample?sampleLink:''}<button class="outline" id="replace">Change file</button></div>`);
  $('replace').onclick=()=>{closeModal();$('upload').click();};
};
$('help').onclick=()=>modal('User guide',`
  <p><b>1. Choose a time series</b><br>Start with the sample or import a CSV. Select one numeric target and a time column. Forelab sorts the observations by time.</p>
  <p><b>2. Set the horizon and tune the model</b><br>Each row is one step. You need at least the context length plus twice the horizon. Try changing one setting per run, such as the learning rate or the number of epochs.</p>
  <p><b>3. Run the experiment and compare errors</b><br>Validation compares both models on the final observations held out of training. Lower errors are better. Forecast uses the latest observations to predict future values. The shaded band spans the 10th to 90th percentiles.</p>
  <p><b>4. Reopen a run</b><br>Open History to revisit settings and results. Forelab saves a copy of the data, settings, predictions, and trained head in <code>local/runs</code> on this computer.</p>
  <div class="align">${sampleLink}</div>`);
$('model').onclick=()=>modal('Chronos-Bolt Tiny',`<p>This time series foundation model from Amazon forecasts one series at a time on your CPU.</p>
  <p><b>What changes during fine-tuning</b><br>Each experiment starts from the original model. Forelab trains only the prediction head, about 1 million of the model’s 8.65 million parameters.</p>
  <p><b>How to read the forecast</b><br>The model uses 16 to 2,048 past observations to forecast up to 64 steps. Lines show median predictions. The actual share of values inside the 80% interval may vary.</p>
  <p class="caption">amazon/chronos-bolt-tiny · Apache License 2.0</p>`);
$('detail').onclick=()=>{
  const {params:p,losses,windows,seconds,history}=record;
  const high=Math.max(...losses), low=Math.min(...losses);
  const pts=losses.map((n,i)=>[losses.length>1?12+i*376/(losses.length-1):200,high===low?42:12+(high-n)/(high-low)*66]);
  modal('Training details',`
    <p><b>Prediction head fine-tuning</b><br>Context ${count(p.context,'step')} · Horizon ${count(p.horizon,'step')} · ${count(windows,'window')}<br>Learning rate ${p.lr} · Batch size ${p.batch} · ${count(p.epochs,'epoch')} · ${seconds} s</p>
    <p><b>Validation period</b><br>${esc(history.labels.at(-p.horizon))} to ${esc(history.labels.at(-1))}</p>
    <p><b>Training loss by epoch</b><br>First ${num(losses[0],4)} · Last ${num(losses.at(-1),4)}</p>
    <svg class="loss-chart" viewBox="0 0 400 111">
      <path d="M12 12H388 M12 45H388 M12 78H388" stroke="#e2e5ee" stroke-dasharray="4 4"/>
      <path d="${curve(pts)}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
      ${pts.map(([x,y],i)=>`<circle cx="${x}" cy="${y}" r="3.5" fill="var(--accent)"><title>Epoch ${i+1} · ${num(losses[i],4)}</title></circle>${i%Math.ceil(losses.length/10)===0?`<text x="${x}" y="103" text-anchor="middle">${i+1}</text>`:''}`).join('')}
    </svg><p class="caption">Quantile loss on the normalized target. Compare runs with the same forecast horizon.</p>`);
};
function stamp(created) {
  return created.slice(0,19).replace('T',' ');
}
async function refreshHistory() {
  const runs=await api('runs');
  $('count').textContent=runs.length;
  $('records').innerHTML=runs.length?`<table>
    <thead><tr><th>Dataset / Run time</th><th>Target</th><th>Context / Horizon</th><th>Learning rate</th><th>Epochs</th><th>Batch</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>Actions</th></tr></thead>
    <tbody>${runs.map(({id,created,data:d,params:p,scores:{tuned:t}})=>`
      <tr><td><b>${esc(d.name)}</b><span class="sub">${stamp(created)}</span></td><td>${esc(d.target)}</td><td>${p.context} / ${p.horizon}</td><td>${p.lr}</td><td>${p.epochs}</td><td>${p.batch}</td>
      <td>${num(t.mae)}</td><td>${num(t.rmse)}</td><td>${t.mape==null?'—':num(t.mape)+'%'}</td>
      <td><div class="align"><button class="link" data-load="${id}">Load</button><button class="icon-btn" data-delete="${id}" aria-label="Delete experiment">${icon('trash')}</button></div></td></tr>`).join('')}</tbody></table>`
    :`<div class="empty">${icon('history')}<b>No experiments yet</b>Run an experiment to see its settings and validation metrics here.</div>`;
  document.querySelectorAll('[data-load]').forEach(b=>b.onclick=()=>openLab(b.dataset.load));
  document.querySelectorAll('[data-delete]').forEach(b=>b.onclick=()=>{
    const id=b.dataset.delete, item=runs.find(r=>r.id===id);
    if (busy) return toast('Wait for the current experiment to finish before deleting a run.');
    modal('Delete experiment?',`<p><b>${esc(item.data.name)} · ${stamp(item.created)}</b></p>
      <p>This will delete the saved data copy, trained head, and results for this run. Your original file will stay intact.</p>
      <div class="align"><button class="outline" id="no">Cancel</button><button class="primary danger" id="yes">Delete</button></div>`);
    $('no').onclick=closeModal;
    $('yes').onclick=async()=>{
      closeModal();
      try {
        await api('runs/'+id,{method:'DELETE'});
        if (sourceId===id) await load('sample');
        await refreshHistory();
        toast('Experiment deleted.');
      } catch (e){toast(e.message);}
    };
  });
}
async function openLab(id) {
  if (busy) return toast('Wait for the current experiment to finish before loading another run.');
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
