'use strict';
const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const labels = {'nvidia/nemotron-3-ultra-550b-a55b:free':'Nemotron Ultra', 'nvidia/nemotron-3.5-lightning:free':'Nemotron Lightning', 'openai/gpt-oss-120b':'GPT OSS · Groq', 'gpt-4o-mini':'GPT-4o mini · OpenAI'};
const stageNames = {researcher:'Finding useful sources',analyst:'Organizing the findings',fact_checker:'Checking the evidence',writer:'Writing your report'};
let configuration = {}, reports = [], current = null, timer = null, busy = false;
let draft = {topic:'', model:'', max_sources:8};
try { draft = {...draft, ...JSON.parse(sessionStorage.getItem('atlas-draft') || '{}')}; } catch { /* Storage may be disabled. */ }
const saveDraft = () => { try { sessionStorage.setItem('atlas-draft', JSON.stringify(draft)); } catch { /* Optional convenience. */ } };
const activeStatus = status => ['queued','running'].includes(status);
const selectedId = () => location.hash.startsWith('#report/') ? location.hash.slice(8) : null;
const dateLabel = value => { const d = new Date(value); return Number.isNaN(d.getTime()) ? '' : d.toLocaleDateString(undefined,{month:'short',day:'numeric'}); };
async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(typeof body.detail === 'string' ? body.detail : 'We could not load that information. Please try again.');
  return body;
}
function announce(message) { $('#notice').textContent = message; }
function history() {
  $('#history').innerHTML = reports.length ? reports.map(r => `<a class="history-item ${r.id === selectedId() ? 'active' : ''}" href="#report/${encodeURIComponent(r.id)}"><span class="history-title">${esc(r.topic)}</span><small>${esc(dateLabel(r.created_at))} · ${r.status==='complete'?'Ready to read':activeStatus(r.status)?'In progress':r.status==='interrupted'?'Interrupted':'Could not finish'}</small></a>`).join('') : '<p class="empty-note">A fresh page.<br>Your research reports will appear here.</p>';
}
function connectionDetails() {
  const rows = [['AI service', Object.values(configuration.configured_providers || {}).some(Boolean)], ['Web search', Object.values(configuration.search_providers || {}).some(Boolean)]];
  $('#setup-content').innerHTML = `<p class="muted">Connections are managed by the workspace owner. Keys stay on the server.</p>${rows.map(([name,ready])=>`<div class="connection"><b>${name}</b><span>${ready?'Key configured':'Needs setup'}</span></div>`).join('')}<p class="hint">A configured key does not guarantee that the service is available or has remaining credits.</p>${configuration.ready?'':'<p>Ask the workspace owner to add an AI provider key and a Tavily or Firecrawl key to the local <code>.env</code> file, then restart Research Atlas.</p>'}<p class="muted">Your questions and collected evidence are sent to the selected AI provider. Search queries and page addresses are sent to web-search services. Provider charges may apply.</p>`;
  $('#setup').showModal();
}
function home() {
  current = null;
  const usable = (configuration.models || []).filter(m => configuration.configured_providers?.[m]);
  if (!usable.includes(draft.model)) draft.model = configuration.default_model || usable[0] || '';
  $('#content').innerHTML = `<section class="intro"><div class="eyebrow">A QUESTION IS A GOOD PLACE TO START</div><h1>Make room for<br><em>a clearer picture.</em></h1><p>Explore a topic, weigh the evidence, and leave with a report you can actually use.</p></section>
    ${!configuration.ready?'<div class="notice">Your research desk needs a connection before it can start. <button class="text-button" id="connect">See what’s needed</button></div>':''}
    ${configuration.active_run?`<div class="notice">A report is already being researched. <a href="#report/${encodeURIComponent(configuration.active_run)}">Follow its progress →</a></div>`:''}
    <form id="research-form" class="composer"><label for="topic">What would you like to understand?</label><textarea id="topic" name="topic" required minlength="3" maxlength="2000" placeholder="For example: What should I consider before buying an electric car?">${esc(draft.topic)}</textarea>
    <div class="composer-actions"><small>We’ll find sources, check the evidence, and bring it together. This can take a few minutes.</small><button class="primary" id="start" ${!configuration.ready||configuration.active_run?'disabled':''}>Research this topic <span aria-hidden="true">↗</span></button></div>
    <details class="options"><summary>Research options</summary><div class="option-fields"><div><label for="model">AI service</label><select id="model">${usable.length?usable.map(m=>`<option value="${esc(m)}" ${draft.model===m?'selected':''}>${esc(labels[m]||m)}</option>`).join(''):'<option>No service connected</option>'}</select></div><div><label for="depth">How much detail?</label><select id="depth"><option value="4" ${draft.max_sources===4?'selected':''}>Quick overview · up to 4 sources</option><option value="8" ${draft.max_sources===8?'selected':''}>Balanced · up to 8 sources</option><option value="12" ${draft.max_sources===12?'selected':''}>Deeper look · up to 12 sources</option></select></div></div><p class="hint">More sources may take longer. Usage is billed under your connected provider’s plan. Questions and evidence are shared with that provider.</p></details></form>
    <section class="examples"><h2>Or follow your curiosity</h2><div class="example-grid">${[['01','Compare the practical benefits and limitations of electric cars for everyday commuting.','Make a better decision'],['02','What does current evidence say about walking and its effects on health?','Explore the evidence'],['03','Explain how solar panels work and the main factors that affect their output.','Understand something new']].map(([n,q,label])=>`<button class="example" type="button" data-question="${esc(q)}"><span>${n} /</span>${label} <span aria-hidden="true" style="display:inline;font-size:14px">↗</span></button>`).join('')}</div></section>
    <section class="how" aria-label="How research works"><div><b><span class="step-number">01</span> Follow the sources</b>Find relevant material.</div><div><b><span class="step-number">02</span> Check the evidence</b>Keep uncertainty visible.</div><div><b><span class="step-number">03</span> Take it with you</b>Read, copy, or download.</div></section>`;
  $('#connect')?.addEventListener('click', connectionDetails);
  $('#topic').addEventListener('input',e=>{draft.topic=e.target.value;saveDraft();});
  $('#model').addEventListener('change',e=>{draft.model=e.target.value;saveDraft();});
  $('#depth').addEventListener('change',e=>{draft.max_sources=Number(e.target.value);saveDraft();});
  document.querySelectorAll('[data-question]').forEach(b=>b.addEventListener('click',()=>{draft.topic=b.dataset.question;$('#topic').value=draft.topic;saveDraft();$('#topic').focus();}));
  $('#research-form').addEventListener('submit',startResearch);
}
async function startResearch(event) {
  event.preventDefault();
  if (busy) return;
  const topic = $('#topic').value.trim();
  if (topic.length < 3) { announce('Please enter a question with at least three characters.'); $('#topic').focus(); return; }
  busy = true; $('#start').disabled = true; announce('');
  try {
    const run = await api('/api/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic,model:draft.model,max_sources:draft.max_sources,search_provider:'hybrid'})});
    configuration.active_run = run.id;
    reports.unshift(run); location.hash = 'report/'+run.id; history();
  } catch (error) { announce(error.message); }
  finally { busy = false; if ($('#start')) $('#start').disabled = !configuration.ready || Boolean(configuration.active_run); }
}
function safeUrl(value) { try { const u = new URL(value); return ['http:','https:'].includes(u.protocol) && !u.username && !u.password ? u.href : null; } catch { return null; } }
function inline(text, sources) {
  // Escape first; only controlled emphasis and validated citation links become HTML.
  return esc(text.replace(/\\([\\`*_{}\[\]<>#|])/g,'$1')).replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>').replace(/\[(S[a-zA-Z0-9_-]+)\]/g,(match,id)=>{
    const url = safeUrl(sources.find(s=>s.id===id)?.url);
    return url ? `<a class="citation" href="${esc(url)}" target="_blank" rel="noopener noreferrer" aria-label="Open source ${esc(id)}">[${esc(id)}]</a>` : match;
  });
}
function renderMarkdown(markdown, sources) {
  return markdown.split(/\r?\n/).map(line=>{
    const reference = line.match(/^\[([^\]]+)\]:\s*<(.+)>$/);
    if (reference) { const url=safeUrl(reference[2]); return url?`<p><a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(url)}</a></p>`:''; }
    const heading=line.match(/^(#{1,3}) (.+)$/);
    if(heading) return `<h${heading[1].length}>${inline(heading[2],sources)}</h${heading[1].length}>`;
    if(line.startsWith('- ')) return `<p class="report-list-item">${inline(line.slice(2),sources)}</p>`;
    return line.trim()?`<p>${inline(line,sources)}</p>`:'';
  }).join('');
}
function sourceList(sources) {
  if(!sources.length) return '';
  return `<section class="sources"><h2>Go to the source <span class="muted">(${sources.length})</span></h2><p class="hint">Read the original material and the excerpts used in this report.</p>${sources.map(s=>{const url=safeUrl(s.url);return `<details class="source"><summary>${esc(s.title||'Untitled source')}</summary>${url?`<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">Open original source ↗</a>`:''}<p>${esc(s.content)}</p></details>`;}).join('')}</section>`;
}
function showReport(run) {
  current=run;
  const sources=run.sources||[], isActive=activeStatus(run.status);
  const completedStages=new Set((run.events||[]).map(e=>e.stage));
  const completed=run.status==='complete';
  let body=`<section class="report-header"><div class="eyebrow">${completed?'YOUR RESEARCH, BROUGHT TOGETHER':isActive?'RESEARCH IN PROGRESS':'YOUR RESEARCH'}</div><h1>${esc(run.topic)}</h1><div class="report-meta">${esc(labels[run.model]||run.model)} · ${sources.length} sources collected${run.created_at?' · '+esc(dateLabel(run.created_at)):''}</div></section>`;
  if(isActive) {
    let next='Finding useful sources';
    for(const key of Object.keys(stageNames)) {if(!completedStages.has(key)){next=stageNames[key];break;}}
    if (run.activity?.length) next = esc(run.activity.at(-1).label);
    body+=`<section class="progress-card" aria-live="polite"><div class="progress-heading"><span class="spinner" aria-hidden="true"></span><h2>${next}</h2></div><p class="progress-detail">You can leave this page and return from Your reports. Keep Research Atlas running on this computer.</p><ol class="steps">${Object.keys(stageNames).map((key,i)=>`<li class="${completedStages.has(key)?'done':''}">${completedStages.has(key)?'✓':String(i+1).padStart(2,'0')} ${['Find sources','Organize findings','Check evidence','Write report'][i]}</li>`).join('')}</ol></section>`;
  } else if(completed) {
    body+=`<div class="actions"><a class="primary" href="/api/runs/${encodeURIComponent(run.id)}/download?format=pdf">Download PDF ↓</a><a class="secondary" href="/api/runs/${encodeURIComponent(run.id)}/download">Save Markdown</a><button class="secondary" id="copy-report">Copy report</button></div><article class="paper report-body" aria-label="Research report">${renderMarkdown(run.report||'',sources)}</article>`;
  } else {
    body+=`<section class="warning"><h2 class="error-title">${run.status==='interrupted'?'This research was interrupted':'We couldn’t finish this report'}</h2><p>${esc(run.status==='interrupted'?'Research Atlas closed before the report finished. You can start the same question again.':run.error_help||'The research service could not complete this request. Try again or choose another connected AI service.')}</p><button class="secondary" id="retry">Try this question again</button></section>`;
  }
  if((run.warnings||[]).length) body+=`<details class="warning"><summary>Some sources or research steps were unavailable (${run.warnings.length})</summary><p>These limits may affect the report’s coverage. Review the evidence before relying on its conclusions.</p></details>`;
  const activity = run.activity || [];
  if (activity.length || isActive) {
    const latest = activity.at(-1);
    body += `<section class="activity-panel" aria-label="Live research activity"><div class="activity-title"><div><div class="eyebrow">RESEARCH CONTROL ROOM</div><h2>${isActive ? 'Your research, in motion' : 'How this report came together'}</h2></div><span class="live-badge">${isActive ? '● LIVE' : 'SESSION LOG'}</span></div><div class="activity-stats"><div><small>Selected model</small><strong>${esc(labels[run.model] || run.model)}</strong></div><div><small>Evidence collected</small><strong>${sources.length} sources</strong></div><div><small>Current operation</small><strong>${esc(isActive ? latest?.label || 'Starting research' : run.status)}</strong></div></div><p class="hint">Live operation updates from the research engine. Model reasoning is private.</p><ol class="activity-feed">${activity.slice(-12).reverse().map((event,i)=>`<li><span class="${isActive && i===0 && event.status==='running' ? 'spinner' : 'activity-mark'}" aria-hidden="true">${event.status==='complete'?'✓':event.status==='failed'?'!':isActive && i===0?'':'·'}</span><div><b>${esc(event.label)}</b><small>${esc(event.status==='running'?'Started':event.status==='complete'?'Completed':'Could not complete')}</small></div><time>${esc(new Date(event.at).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'}))}</time></li>`).join('') || '<li>Preparing your research workspace…</li>'}</ol></section>`;
  }
  body+=sourceList(sources); $('#content').innerHTML=body;
  $('#retry')?.addEventListener('click',()=>{draft={topic:run.topic,model:run.model,max_sources:run.options?.max_sources||8};saveDraft();location.hash='new';});
  $('#copy-report')?.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(run.report);announce('Report copied.');}catch{announce('Copy is unavailable in this browser. Use Save Markdown to keep the report.');}});
}
async function loadReport(id) {
  try {
    const run=await api('/api/runs/'+encodeURIComponent(id));
    if(selectedId()!==id) return;
    showReport(run);
    if(activeStatus(run.status)) { configuration.active_run=id; timer=setTimeout(()=>loadReport(id),2000); }
    else { if(configuration.active_run===id) configuration.active_run=null; reports=await api('/api/runs');history(); }
  } catch(error) { if(selectedId()!==id)return; announce(error.message);$('#content').innerHTML='<p>This report could not be loaded. <a href="#new">Return to your research desk.</a></p>'; }
}
function route() { clearTimeout(timer);announce('');history();const id=selectedId();if(id){$('#content').innerHTML='<p class="loading">Opening report…</p>';loadReport(id);}else home(); }
async function refresh() {
  try { [configuration,reports]=await Promise.all([api('/api/config'),api('/api/runs')]);route(); }
  catch(error) {announce(error.message);$('#content').innerHTML='<p>Could not connect to Research Atlas. Make sure the app is running, then use Refresh reports.</p>';}
}
$('#refresh').addEventListener('click',refresh);
$('#setup-open').addEventListener('click',connectionDetails);
$('#setup-close').addEventListener('click',()=>$('#setup').close());
window.addEventListener('hashchange',route);
refresh();
