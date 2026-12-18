/** @file report.js @brief Explore matched cases locally in a standalone report. */
// Each packed row contains NAME_KEYS, wall times (8–9), ratio (10), CVs (11–12), name (13), diagnostics (14–15).
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{
  const t=e.target.closest('[data-tip]');
  if(!t){tip.style.display='none';return;}
  tip.textContent=t.dataset.tip;tip.style.display='block';
  const r=tip.getBoundingClientRect();
  let x=e.clientX+14,y=e.clientY+14;
  if(x+r.width>innerWidth-8)x=e.clientX-r.width-14;
  if(y+r.height>innerHeight-8)y=e.clientY-r.height-14;
  tip.style.left=x+'px';tip.style.top=y+'px';
});
const fmtT=ns=>ns>=1e9?(ns/1e9).toPrecision(3)+' s':ns>=1e6?(ns/1e6).toPrecision(3)+' ms':ns>=1e3?(ns/1e3).toPrecision(3)+' µs':ns.toPrecision(3)+' ns';
const fmtCv=c=>c==null?'—':(c*100).toFixed(1)+'%';
function cls(s){return s>1+THR?['up','▲']:s<1/(1+THR)?['down','▼']:['flat','●'];}
function showTimings(r){
  document.getElementById('case-name').textContent=r?r[13]:'No matching case';
  const body=document.querySelector('#timings tbody');
  if(!r){body.innerHTML='';return;}
  const values=[['Total wall',r[8],r[9]]];
  for(const [key,label] of Object.entries(TIMINGS)){
    const a=r[14][key],b=r[15][key];
    if(a!=null||b!=null)values.push([label,a,b]);
  }
  const max=Math.max(...values.map(([,a,b])=>Math.max(a||0,b||0)));
  const pair=v=>'<td>'+(v==null?'':'<i style="width:'+100*v/max+'%"></i>')+
    '</td><td class="num">'+(v==null?'—':fmtT(v))+'</td>';
  body.innerHTML=values.map(([label,a,b])=>'<tr><td>'+label+'</td>'+pair(a)+pair(b)+
    '<td class="num">'+(a>0&&b>0?(a/b).toFixed(3)+'×':'—')+'</td></tr>').join('');
}

const byId = id => document.getElementById(id);
const group = byId('group'), split = byId('split'), query = byId('q');
const filters = new Map();
const pageSize = 100;
let matrixPosition;
let individual = false, page = 0, selected = null, previousFilters = null;
let groupSort = {key:'mean', dir:1}, caseSort = {key:10, dir:1};
const compareText = new Intl.Collator('en', {numeric:true}).compare;
const ratio = n => n.toFixed(3) + '×';
const noisy = r => Math.max(r[11] || 0, r[12] || 0) > THR;

function compare(a, b, key) {
    if (key === 5 || key === 6) {
        const pixels = s => s.split('x').reduce((p, n) => p * Number(n), 1);
        return pixels(a) - pixels(b) || compareText(a, b);
    }
    return typeof a === 'number' ? a - b : compareText(a, b);
}

function unique(rows, i) {
    return [...new Set(rows.map(r => r[i]))].sort((a,b) => compare(a,b,i));
}

function setupControls() {
    split.add(new Option('None', ''));
    KEYS.forEach((key, i) => {
        const values = unique(CASES, i);
        if (i && values.length === 1 && !values[0]) return;
        group.add(new Option(key, i));
        if (values.length < 2) return;
        if (i !== 7) split.add(new Option(key, i));
        const select = document.createElement('select');
        select.setAttribute('aria-label', key);
        const labels = ['operators','backends','dtypes','layouts','batches','sizes','destinations','parameters'];
        select.add(new Option('All ' + labels[i], ''));
        for (const v of values) select.add(new Option(key + ' · ' + (v || '—'), '=' + v));
        select.onchange = () => {
            previousFilters?.delete(i);
            refresh();
        };
        filters.set(i, select);
        byId('filters').append(select);
    });
}

function reset() {
    query.value = byId('st').value = '';
    byId('noise').checked = false;
    filters.forEach(s => s.value = '');
    group.value = '0';
    split.value = ['1','2','3','4','5'].find(i => filters.has(+i)) || '';
    groupSort = {key:'mean', dir:1};
    caseSort = {key:10, dir:1};
    previousFilters = null;
    matrixPosition = null;
    individual = false;
    refresh();
}

/** Keep matrix selections separate from the filters used to enter the matrix. */
function drill(entries) {
    previousFilters = new Map();
    for (const [key,value] of entries) {
        const select = filters.get(key);
        if (select) {
            previousFilters.set(key, select.value);
            select.value = '=' + value;
        }
    }
    individual = true;
    refresh();
    byId('explore').scrollIntoView();
}

function summarize(rows) {
    let sum = 0, low = Infinity, high = 0, up = 0, down = 0, noise = 0;
    for (const r of rows) {
        const x = r[10], verdict = cls(x)[0];
        sum += Math.log(x);
        low = Math.min(x, low);
        high = Math.max(x, high);
        up += verdict === 'up';
        down += verdict === 'down';
        noise += noisy(r);
    }
    return {mean:Math.exp(sum / rows.length), low, high, up, down, noise, count:rows.length};
}

function button(label, action) {
    const b = document.createElement('button');
    b.textContent = label;
    b.onclick = action;
    return b;
}

/** Reuse column descriptors for sorting and display. Missing data always sorts last. */
function table(id, rows, columns, sort, draw) {
    const el = byId(id);
    el.replaceChildren();
    const head = el.createTHead().insertRow();
    const body = el.createTBody();
    for (const [key,label] of columns) {
        const th = document.createElement('th');
        const active = key === sort.key;
        if (active) th.setAttribute('aria-sort', sort.dir > 0 ? 'ascending' : 'descending');
        th.append(button(label, () => {
            sort.dir = active ? -sort.dir : 1;
            sort.key = key;
            refresh();
        }));
        head.append(th);
    }
    rows.sort((a,b) => {
        const x = a[sort.key], y = b[sort.key];
        if (x == null || y == null) return Number(x == null) - Number(y == null);
        return sort.dir * compare(x, y, sort.key === 'name' ? +group.value : sort.key);
    });
    const start = individual ? page * pageSize : 0;
    const visible = individual ? rows.slice(start, start + pageSize) : rows;
    for (const r of visible) draw(body.insertRow(), r);
    if (!rows.length) {
        const cell = body.insertRow().insertCell();
        cell.colSpan = columns.length;
        cell.textContent = 'No matching cases. Adjust filters or reset.';
    }
    el.parentElement.scrollTop = 0;
    return visible;
}

function heat(cell, x, action, tipText) {
    const [tone, glyph] = cls(x);
    cell.className = tone;
    const label = glyph + ' ' + ratio(x);
    if (action) {
        cell.append(button(label, action));
        cell.dataset.tip = tipText;
    } else cell.textContent = label;
    if (tone !== 'flat') {
        const intensity = Math.min(36, 7 + Math.abs(Math.log2(x)) * 40);
        cell.style.backgroundColor = 'color-mix(in srgb, currentColor ' + intensity + '%, transparent)';
    }
}

function matrix(rows) {
    const key = +group.value, axis = split.value === '' ? null : +split.value;
    const values = axis === null ? [] : unique(rows, axis);
    const columns = [['name', KEYS[key]], ['mean','Geomean'], ['count','Cases'],
        ['down','▼ Slower'], ['up','▲ Faster'], ['noise','High CV'], ['low','Min'], ['high','Max']];
    values.forEach(v => columns.push(['split:'+v, v || '—']));
    if (!columns.some(([k]) => k === groupSort.key)) groupSort = {key:'mean', dir:1};

    const groups = new Map();
    for (const r of rows) {
        if (!groups.has(r[key])) groups.set(r[key], []);
        groups.get(r[key]).push(r);
    }
    const data = [];
    for (const [name, members] of groups) {
        const row = {name, ...summarize(members), parts:new Map()};
        for (const v of values) {
            const subset = members.filter(r => r[axis] === v);
            if (!subset.length) continue;
            const stats = summarize(subset);
            row.parts.set(v, stats);
            row['split:'+v] = stats.mean;
        }
        data.push(row);
    }
    table('summary', data, columns, groupSort, (tr, r) => {
        const open = () => drill([[key,r.name]]);
        tr.insertCell().append(button(r.name || '—', open));
        const describe = s => s.count + ' cases · ' + s.down + ' slower · ' + s.up + ' faster';
        heat(tr.insertCell(), r.mean, open, describe(r));
        for (const n of [r.count,r.down,r.up,r.noise,ratio(r.low),ratio(r.high)]) {
            tr.insertCell().textContent = n;
        }
        for (const v of values) {
            const cell = tr.insertCell(), stats = r.parts.get(v);
            if (!stats) cell.textContent = '—';
            else heat(cell, stats.mean, () => drill([[key,r.name],[axis,v]]), describe(stats));
        }
    });
}

function cases(rows) {
    const labels = [...KEYS,'Baseline','Candidate','Speedup','CV base','CV cand'];
    const order = [0,10,8,9,1,2,3,4,5,6,11,12,7].filter(i => i >= 8 || CASES.some(r => r[i]));
    const visible = table('cases', rows, order.map(i => [i,labels[i]]), caseSort, (tr,r) => {
        tr.onclick = () => {
            selected = r;
            byId('cases').querySelector('.selected')?.classList.remove('selected');
            tr.classList.add('selected');
            showTimings(r);
        };
        for (const i of order) {
            const cell = tr.insertCell();
            if (i === 0) cell.append(button(r[i]));
            else if (i === 10) heat(cell, r[i]);
            else if (i >= 11) {
                cell.textContent = fmtCv(r[i]);
                if (r[i] > THR) cell.className = 'warn';
            } else cell.textContent = i >= 8 ? fmtT(r[i]) : r[i] || '—';
        }
    });
    const start = page * pageSize;
    byId('range').textContent = rows.length ? (start+1)+'–'+(start+visible.length)+' of '+rows.length : '';
    const pages = byId('page');
    const total = Math.ceil(rows.length / pageSize);
    if (pages.length !== total) {
        pages.replaceChildren();
        for (let i = 0; i < total; i++) pages.add(new Option('Page ' + (i+1), i));
    }
    pages.hidden = total <= 1;
    pages.value = page;
    byId('prev').disabled = !page;
    byId('next').disabled = start + pageSize >= rows.length;
    if (visible.length) byId('cases').tBodies[0].rows[Math.max(0,visible.indexOf(selected))].click();
    else showTimings(null);
}

function refresh() {
    page = 0;
    render();
}

function render() {
    tip.style.display = 'none';
    for (const o of split.options) o.disabled = o.value === group.value;
    if (split.value === group.value) split.value = '';
    byId('back').hidden = !previousFilters;
    if (individual && !byId('matrix').hidden) {
        const scroll = byId('summary').parentElement;
        matrixPosition = [scroll.scrollLeft, scroll.scrollTop];
    }
    byId('matrix').hidden = individual;
    byId('individuals').hidden = !individual;
    byId('groups').setAttribute('aria-pressed', !individual);
    byId('individual').setAttribute('aria-pressed', individual);
    const active = [...filters].filter(([,s]) => s.value);
    const status = byId('st').value, highCV = byId('noise').checked;
    let re;
    try { re = new RegExp(query.value, 'i'); } catch { re = null; }
    query.setAttribute('aria-invalid', !re);
    const rows = CASES.filter(r => re && re.test(r[13]) &&
        (!status || cls(r[10])[0] === status) && (!highCV || noisy(r)) &&
        active.every(([key,s]) => r[key] === s.value.slice(1)));
    const count = byId('cnt');
    count.textContent = re ? rows.length+' of '+CASES.length+' matched cases' : 'Invalid regular expression';
    if (rows.length) {
        const s = summarize(rows);
        count.textContent += '   ·   '+ratio(s.mean)+' geomean   ·   '+s.down+' slower   ·   '+s.up+' faster   ·   '+s.noise+' high CV';
    }
    if (individual) cases(rows);
    else matrix(rows);
}

byId('back').onclick = byId('groups').onclick = () => {
    const scroll = byId('summary').parentElement;
    previousFilters?.forEach((value,key) => filters.get(key).value = value);
    previousFilters = null;
    individual = false;
    refresh();
    if (matrixPosition) scroll.scrollTo(...matrixPosition);
};
byId('individual').onclick = () => { individual = true; refresh(); };
byId('page').onchange = e => { page = +e.target.value; render(); };
byId('prev').onclick = () => { page--; render(); };
byId('next').onclick = () => { page++; render(); };
byId('reset').onclick = reset;
group.onchange = split.onchange = byId('st').onchange = byId('noise').onchange = refresh;
query.oninput = refresh;
setupControls();
reset();
