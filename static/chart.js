// The curves interpolate observed points without overshooting local extrema.
function curve(points) {
  if (!points.length) return '';
  let path = 'M' + points[0].join(',');
  const slopes = points.slice(1).map((p, i) => p[1] - points[i][1]);
  const tangent = i => {
    if (i === 0) return slopes[0];
    if (i === slopes.length) return slopes[i-1];
    const a = slopes[i-1], b = slopes[i];
    return a*b > 0 ? 2*a*b / (a+b) : 0;
  };
  for (let i = 1; i < points.length; i++) {
    const [x0,y0] = points[i-1], [x,y] = points[i], third = (x-x0)/3;
    path += 'C' + [x0+third,y0+tangent(i-1)/3,x-third,y-tangent(i)/3,x,y].join(',');
  }
  return path;
}

function shortLabel(value, first, last, compact) {
  if (!/^\d{4}-\d\d-\d\d/.test(value)) return value;
  const sameDay = first.slice(0,10) === last.slice(0,10);
  const day = value.slice(5,10).replace('-', '/');
  if (value.length <= 10) return Number(last.slice(0,4))-Number(first.slice(0,4)) < 2 ? day : value.slice(0,7).replace('-', '.');
  if (sameDay) return value.slice(11, first.slice(0,16) === last.slice(0,16) ? 19 : 16);
  return day + ' ' + value.slice(11, compact ? 13 : 16) + (compact ? '시' : '');
}

function axisRange(values, count) {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi === lo) { const d = Math.abs(hi)*0.08 || 1; lo -= d; hi += d; }
  const unit = (hi-lo) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(unit)));
  const step = ([1,1.5,2,2.5,3,4,5,6,8,10].find(n => n * mag >= unit) || 10) * mag;
  const bottom = Math.floor(lo/step) * step, top = Math.ceil(hi/step) * step;
  const ticks = Array.from({length: 1 + Math.round((top-bottom)/step)}, (_,i) => +(top-i*step).toPrecision(13));
  return {bottom,top,ticks};
}

function axisText(value) {
  const a = Math.abs(value);
  if (a >= 1e6 || (a > 0 && a < 0.001)) return value.toExponential(2);
  return value.toLocaleString('en-US', {maximumFractionDigits: 6});
}

class ForecastChart {
  constructor(el) {
    this.el = el;
    this.hidden = new Set();
    this.keys = {actual:'실제값', base:'기본 모델', tuned:'파인튜닝', band:'80% 예측 구간'};
    this.buttons = Array.from(document.querySelectorAll('#legend button'));
    this.buttons.forEach(btn => btn.onclick = () => {
      const key = btn.dataset.key;
      if (this.hidden.has(key)) this.hidden.delete(key);
      else if (this.hidden.size < 3 && this.record?.future) this.hidden.add(key);
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(el);
    el.onpointermove = e => this.hover(e);
    el.onpointerdown = e => this.hover(e);
    el.onpointerleave = el.onblur = () => { if (this.overlay) this.overlay.hidden = true; };
    el.onkeydown = e => {
      if (e.key === 'Escape') el.onblur();
      if (['ArrowLeft','ArrowRight'].includes(e.key) && this.showPoint) {
        e.preventDefault();
        this.showPoint(this.index + (e.key === 'ArrowRight' ? 1 : -1));
      }
    };
  }
  set(record, mode) {
    if (this.record !== record) this.hidden.clear();
    this.record = record;
    this.mode = mode;
    this.draw();
  }
  hover(event) {
    if (!this.showPoint) return;
    this.showPoint(Math.round((event.clientX-this.el.getBoundingClientRect().left-this.left)/this.step));
  }
  draw() {
    const el = this.el, W = el.clientWidth, H = el.clientHeight;
    if (!W || !H || !this.record) return;
    const r = this.record, prediction = r[this.mode], preview = !prediction;
    const visible = key => !this.hidden.has(key) && (!preview || key==='actual');
    for (const b of this.buttons) {
      b.hidden = preview && b.dataset.key !== 'actual';
      b.setAttribute('aria-pressed', visible(b.dataset.key));
      b.disabled = preview;
    }
    this.showPoint = null;
    if (!r.history) {
      el.innerHTML = '<div class="empty">시간 열과 예측 대상을 확인해 주세요.</div>';
      return;
    }
    const future = this.mode === 'future' && !preview;
    const horizon = prediction?.tuned.length ?? 0;
    const before = Math.min(r.history.values.length - (future ? 0 : horizon), preview ? 200 : Math.max(16,2*horizon));
    const keep = before + (future ? 0 : horizon);
    const actual = r.history.values.slice(-keep);
    const labels = r.history.labels.slice(-keep).concat(future ? r.dates : []);
    const n = labels.length;
    const values = [...actual];
    if (!preview) values.push(...prediction.base,...prediction.tuned,...prediction.lower,...prediction.upper);
    const {bottom, top, ticks} = axisRange(values, H > 350 ? 6 : 5);
    const yLabels = ticks.map(axisText);
    const left = this.left = Math.max(33, Math.max(...yLabels.map(s=>s.length))*7.3+12);
    const edge = W-10, floor = H-32, ceil = 18;
    const step = this.step = (edge-left)/(n-1);
    const x = i => left+i*step;
    const y = value => floor - (value-bottom)/(top-bottom)*(floor-ceil);
    const start = x(before-0.5);
    const pts = (list, offset=0) => list.map((v,i)=>[x(i+offset),y(v)]);
    let svg = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">
      <defs>
        <linearGradient id="actual-area" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#437ffa" stop-opacity="0.16"/><stop offset="100%" stop-color="#437ffa" stop-opacity="0.012"/>
        </linearGradient>
      </defs>`;
    if (!preview) svg += `<rect x="${start}" y="${ceil}" width="${edge-start}" height="${floor-ceil}" fill="#f7f6ff"/>`;
    ticks.forEach((value,i) => {
      svg += `<line x1="${left}" x2="${edge}" y1="${y(value)}" y2="${y(value)}" stroke="#e2e6f0" ${i===ticks.length-1?'':'stroke-dasharray="4 4"'}/>
        <text x="${left-13}" y="${y(value)+4}" text-anchor="end">${yLabels[i]}</text>`;
    });
    const compact = W < 520;
    const desired = (n-1) / Math.max(2, Math.min(8, Math.floor((edge-left)/(compact ? 87 : 109))));
    const stride = [1,2,3,4,6,8,12,16,24,32,48,64,96].find(k=>k>=desired) || Math.ceil(desired);
    for (let i = 0; i < n; i+=stride) {
      const label = shortLabel(labels[i],labels[0],labels[n-1],compact);
      const width = label.length*6.1;
      const tx = Math.min(W-width/2-2,Math.max(width/2+1,x(i)));
      svg += `<text x="${tx}" y="${H-6}" text-anchor="middle">${label}</text>`;
    }
    if (!preview && visible('band')) {
      const low = pts(prediction.lower, before), high = pts(prediction.upper,before);
      low.unshift([x(before-1), y(actual[before-1])]);
      high.unshift(low[0]);
      svg += `<path d="${curve(high)} ${curve(low.reverse()).replace(/^M/,'L')}Z" fill="#7655f4" opacity=".19"/>`;
    }
    const stroke = (points, style) => `<path d="${curve(points)}" fill="none" stroke-linejoin="round" stroke-linecap="round" ${style}/>`;
    if (visible('actual')) {
      const points = pts(actual);
      svg += `<path d="${curve(points)}L${x(actual.length-1)},${floor}L${left},${floor}Z" fill="url(#actual-area)"/>`;
      svg += stroke(points, 'stroke="var(--actual)" stroke-width="2.6"');
    }
    if (!preview) {
      const predicted = key => [[x(before-1), y(actual[before-1])], ...pts(prediction[key],before)];
      if (visible('tuned')) svg += stroke(predicted('tuned'), 'stroke="var(--tuned)" stroke-width="2.9"');
      if (visible('base')) svg += stroke(predicted('base'), 'stroke="var(--base)" stroke-width="2.1" stroke-dasharray="5 5"');
      const mark = Math.max(left+35,Math.min(edge-33,start));
      svg += `<line x1="${start}" x2="${start}" y1="${ceil}" y2="${floor}" stroke="#9989f7" stroke-width="1.3" stroke-dasharray="4 4"/>
        <rect x="${mark-31}" y="5" width="62" height="23" rx="6" fill="#edeaff"/>
        <text x="${mark}" y="20.5" text-anchor="middle" class="zone">${future?'예측':'검증'} 시작</text>`;
    }
    el.innerHTML = svg + '</svg><div class="overlay" hidden><div class="hairline"></div><div class="readout"></div></div>';
    const overlay = this.overlay = el.querySelector('.overlay');
    const box = overlay.querySelector('.readout'), rule = overlay.querySelector('.hairline');
    rule.style.cssText = `top:${ceil}px;bottom:${H-floor}px`;
    this.index = before-1;
    this.showPoint = index => {
      const i = this.index = Math.max(0,Math.min(n-1,index)), px=x(i);
      let cards='', marks='';
      for (const key of ['actual','tuned','base','band']) {
        if (!visible(key)) continue;
        const value = key === 'actual' ? actual[i] : prediction[key==='band'?'lower':key][i-before];
        if (value === undefined) continue;
        const suffix = key==='band' ? ' – '+num(prediction.upper[i-before]) : '';
        cards += `<div><span class="dot" style="background:var(--${key})"></span>${this.keys[key]}<b>${num(value)}${suffix}</b></div>`;
        if (!suffix) marks += `<span style="top:${y(value)-ceil}px;background:var(--${key})"></span>`;
      }
      overlay.hidden = !cards;
      if (!cards) return;
      box.innerHTML = '<strong></strong>'+cards;
      box.querySelector('strong').textContent = labels[i];
      rule.innerHTML = marks;
      rule.style.left = px+'px';
      const at = px + box.offsetWidth+16 > W ? px - box.offsetWidth-12 : px+12;
      box.style.left = Math.max(0,Math.min(at,W-box.offsetWidth))+'px';
    };
  }
}
