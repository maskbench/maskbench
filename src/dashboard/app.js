'use strict';
const $ = (id) => document.getElementById(id);
const state = { runs: new Map(), urls: [], videoUrls: [], rows: [], headers: [], sort: -1, direction: 1, csvVersion: 0 };
const compare = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' }).compare;
const pathOf = (file) => file.webkitRelativePath || file.name;
const urlFor = (file) => { const url = URL.createObjectURL(file); state.urls.push(url); return url; };
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function empty(target, message) { target.replaceChildren(element('div', message, 'empty')); }
function options(select, entries, fallback) {
  select.replaceChildren();
  for (const [value, label] of entries) select.add(new Option(label, value));
  select.disabled = !entries.length;
  if (!entries.length) select.add(new Option(fallback, ''));
}
$('open-folder').onclick = () => { $('folder').value = ''; $('folder').click(); };
$('folder').onchange = () => {
  state.runs.clear();
  // Index only media and CSV output files; never read configuration or environment files.
  for (const file of $('folder').files) {
    const path = pathOf(file), parts = path.split('/');
    if (parts.some((part) => part.startsWith('.'))) continue;
    const kind = /\.(mp4|webm|ogg|mov|m4v)$/i.test(file.name) ? 'videos'
      : /\.(png|jpe?g|svg|webp|gif)$/i.test(file.name) ? 'plots'
      : /\.csv$/i.test(file.name) ? 'csvs' : null;
    if (!kind) continue;
    const marker = parts.findIndex((part) => part === 'renderings' || part === 'plots');
    const run = (marker >= 0 ? parts.slice(0, marker) : parts.slice(0, -1)).join('/') || 'Selected folder';
    if (!state.runs.has(run)) state.runs.set(run, { videos: new Map(), plots: [], csvs: [] });
    const entry = state.runs.get(run);
    if (kind === 'videos') {
      const name = marker >= 0 && parts[marker] === 'renderings' && parts.length > marker + 2
        ? parts.slice(marker + 1, -1).join('/') : parts.at(-2) || 'Videos';
      if (!entry.videos.has(name)) entry.videos.set(name, []);
      entry.videos.get(name).push(file);
    } else entry[kind].push(file);
  }
  options($('run'), [...state.runs.keys()].sort(compare).map((name) => [name, name]), 'No output files found');
  $('status').textContent = state.runs.size ? `${state.runs.size} run(s) loaded · Files stay in your browser.` : 'No videos, images, or CSV files found. Choose a MaskBench output folder.';
  renderRun();
};
function renderRun() {
  state.csvVersion++;
  document.querySelectorAll('video').forEach((video) => { video.pause(); video.removeAttribute('src'); video.load(); });
  state.urls.forEach((url) => URL.revokeObjectURL(url)); state.urls = [];
  const run = state.runs.get($('run').value);
  options($('video'), [...(run?.videos.keys() || [])].sort(compare).map((name) => [name, name]), 'No videos available');
  options($('csv'), (run?.csvs || []).sort((a, b) => compare(a.name, b.name)).map((file, i) => [String(i), file.name]), 'No CSV files available');
  $('video-count').textContent = run?.videos.size || 0;
  $('plot-count').textContent = run?.plots.length || 0;
  $('csv-count').textContent = run?.csvs.length || 0;
  renderVideos();
  $('plot-grid').replaceChildren();
  for (const file of (run?.plots || []).sort((a, b) => compare(a.name, b.name))) {
    const card = element('article', undefined, 'card'), link = element('a');
    link.href = urlFor(file); link.target = '_blank'; link.rel = 'noopener';
    const img = element('img'); img.src = link.href; img.alt = file.name; img.loading = 'lazy';
    img.onerror = () => { img.alt = `Unable to preview ${file.name}. Open the image to view it.`; };
    link.append(img); card.append(link, caption(file)); $('plot-grid').append(card);
  }
  if (!run?.plots.length) empty($('plot-grid'), 'No plots found in this run.');
  loadCsv();
}
function caption(file) {
  const caption = element('div', undefined, 'caption');
  caption.append(element('h3', file.name));
  return caption;
}
function renderVideos() {
  $('video-grid').querySelectorAll('video').forEach((video) => { video.pause(); video.removeAttribute('src'); video.load(); });
  $('video-grid').replaceChildren();
  state.videoUrls.forEach((url) => URL.revokeObjectURL(url)); state.videoUrls = [];
  const files = state.runs.get($('run').value)?.videos.get($('video').value) || [];
  for (const file of [...files].sort((a, b) => compare(a.name, b.name))) {
    const card = element('article', undefined, 'card'), video = element('video');
    video.controls = false; video.muted = true; video.preload = 'metadata'; video.playsInline = true; video.src = URL.createObjectURL(file); state.videoUrls.push(video.src);
    video.setAttribute('aria-label', file.name);
    ['loadedmetadata', 'timeupdate', 'play', 'pause', 'ended', 'error'].forEach((event) => video.addEventListener(event, updatePlayback));
    const info = caption(file);
    const videoName = pathOf(file).split('/').at(-2) || '';
    const stem = file.name.replace(/\.[^.]+$/, '');
    info.querySelector('h3').textContent = stem.startsWith(`${videoName}_`)
      ? stem.slice(videoName.length + 1) : stem;
    info.title = file.name;
    video.onerror = () => info.append(element('p', 'Preview unavailable: this video’s codec may not be supported by your browser.'));
    card.append(video, info); $('video-grid').append(card);
  }
  if (!files.length) empty($('video-grid'), 'Choose an output folder to explore processed videos.');
  updatePlayback();
  $('playback-status').textContent = '';
  fitVideoGrid();
  if (files.length && !$('videos').hidden) $('videos').scrollIntoView({ block: 'start' });
}
function fitVideoGrid() {
  const grid = $('video-grid');
  if ($('videos').hidden) return;
  grid.style.height = '';
}
window.addEventListener('resize', fitVideoGrid);
const allVideos = () => [...$('video-grid').querySelectorAll('video')];
const readyVideos = () => allVideos().filter((video) => Number.isFinite(video.duration) && video.duration > 0 && !video.error);
const formatTime = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
function updatePlayback() {
  const videos = readyVideos();
  const duration = Math.max(0, ...videos.map((video) => video.duration));
  const playing = videos.find((video) => !video.paused && !video.ended);
  const time = (playing || videos[0])?.currentTime || 0;
  $('play-all').disabled = !videos.length;
  $('play-all').textContent = playing ? 'Pause all' : 'Play all';
  $('seek-all').disabled = !duration;
  $('seek-all').max = duration;
  $('seek-all').value = Math.min(time, duration);
  $('playback-time').textContent = `${formatTime(time)} / ${formatTime(duration)}`;
}
$('play-all').onclick = async () => {
  const videos = readyVideos();
  if (videos.some((video) => !video.paused && !video.ended)) {
    allVideos().forEach((video) => video.pause());
  } else {
    const time = videos.every((video) => video.ended) ? 0 : Number($('seek-all').value);
    videos.forEach((video) => { video.currentTime = Math.min(time, video.duration); });
    const results = await Promise.allSettled(videos.filter((video) => time < video.duration).map((video) => video.play()));
    $('playback-status').textContent = results.some((result) => result.status === 'rejected') ? 'Some videos could not play.' : '';
  }
  updatePlayback();
};
$('seek-all').oninput = () => {
  const time = Number($('seek-all').value);
  readyVideos().forEach((video) => { video.currentTime = Math.min(time, video.duration); });
  updatePlayback();
};
// Handles quoted commas, escaped quotes, CRLF, and multiline CSV fields.
function parseCsv(text) {
  const rows = []; let row = [], field = '', quoted = false;
  text = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === '"') {
      if (quoted && text[i + 1] === '"') { field += '"'; i++; }
      else if (quoted || field === '') quoted = !quoted;
      else field += char;
    } else if (char === ',' && !quoted) { row.push(field); field = ''; }
    else if ((char === '\n' || char === '\r') && !quoted) {
      if (char === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push(row); row = []; field = '';
    } else field += char;
  }
  if (quoted) throw new Error('CSV contains an unclosed quoted field.');
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows.filter((row) => row.some((cell) => cell.trim() !== ''));
}
async function loadCsv() {
  const version = ++state.csvVersion;
  state.rows = []; state.headers = []; state.sort = -1; state.direction = 1;
  $('metric-guide').hidden = true;
  $('metric-descriptions').replaceChildren();
  $('filter').value = ''; $('download').hidden = true; $('row-count').textContent = '';
  const file = state.runs.get($('run').value)?.csvs[Number($('csv').value)];
  if (!file) { empty($('table-container'), 'No CSV results found in this run.'); return; }
  empty($('table-container'), 'Loading results…');
  try {
    const rows = parseCsv(await file.text());
    if (version !== state.csvVersion) return;
    state.headers = rows.shift() || []; state.rows = rows;
    renderMetricGuide();
    $('download').href = urlFor(file); $('download').download = file.name; $('download').hidden = false;
    renderTable();
  } catch (error) {
    if (version === state.csvVersion) empty($('table-container'), `Could not read CSV: ${error.message}`);
  }
}
function renderMetricGuide() {
  const descriptions = {
    rmse: 'Lower is better (0 is ideal). Root mean square of keypoint distances from ground truth, normalized by the person’s bounding-box size.',
    pck: 'Higher is better (1 is ideal). Proportion of keypoints whose normalized distance from ground truth is below the configured threshold. Stored as a fraction from 0 to 1, not a 0–100 percentage.',
    euclideandistance: 'Lower is better (0 is ideal). Distance between predicted and ground-truth keypoints, normalized by the person’s bounding-box size.',
    velocity: 'No universal better direction. Magnitude of predicted keypoint displacement over time. Lower means less motion, which can reflect either stability or missed real movement.',
    acceleration: 'No universal better direction. Magnitude of the change in predicted keypoint velocity. Lower can indicate smoother motion, but genuine motion also produces acceleration.',
    jerk: 'No universal better direction. Magnitude of the change in predicted keypoint acceleration. Lower can indicate less jitter, but does not by itself prove greater accuracy.'
  };
  const list = $('metric-descriptions');
  list.replaceChildren();
  for (const header of state.headers) {
    const key = header.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (['poseestimator', 'model', 'modelname', 'video', 'videoname', ''].includes(key)) continue;
    list.append(element('dt', header), element('dd', descriptions[key] || 'No interpretation is defined for this column in the dashboard. Check the metric definition before ranking values.'));
  }
  $('metric-guide').hidden = !list.children.length;
}
const numeric = (value) => value !== undefined && value.trim() !== '' && Number.isFinite(Number(value));
function renderTable() {
  const query = $('filter').value.toLowerCase();
  const rows = state.rows.filter((row) => row.some((cell) => cell.toLowerCase().includes(query)));
  if (state.sort >= 0) rows.sort((a, b) => {
    const x = a[state.sort] || '', y = b[state.sort] || '';
    return state.direction * (numeric(x) && numeric(y) ? Number(x) - Number(y) : compare(x, y));
  });
  $('row-count').textContent = `${rows.length} of ${state.rows.length} rows`;
  if (!state.headers.length || !rows.length) { empty($('table-container'), 'No matching results.'); return; }
  const table = element('table'), head = element('thead'), heading = element('tr'), body = element('tbody');
  table.append(element('caption', $('csv').selectedOptions[0]?.textContent || 'Results'));
  state.headers.forEach((name, i) => {
    const th = element('th'); th.scope = 'col';
    th.setAttribute('aria-sort', state.sort === i ? (state.direction === 1 ? 'ascending' : 'descending') : 'none');
    const button = element('button', `${name || `Column ${i + 1}`}${state.sort === i ? (state.direction === 1 ? ' ↑' : ' ↓') : ''}`);
    button.onclick = () => { state.direction = state.sort === i ? -state.direction : 1; state.sort = i; renderTable(); };
    th.append(button); heading.append(th);
  });
  head.append(heading);
  for (const row of rows) {
    const tr = element('tr');
    state.headers.forEach((_, i) => tr.append(element('td', row[i] || '', numeric(row[i]) ? 'numeric' : '')));
    body.append(tr);
  }
  table.append(head, body); $('table-container').replaceChildren(table);
}
$('run').onchange = renderRun;
$('video').onchange = renderVideos;
$('csv').onchange = loadCsv;
$('filter').oninput = renderTable;
document.querySelectorAll('.tab').forEach((tab) => {
  tab.onclick = () => {
    document.querySelectorAll('.tab').forEach((button) => {
      const active = button === tab; button.classList.toggle('active', active);
      if (active) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current');
      $(button.dataset.panel).hidden = !active;
    });
    fitVideoGrid();
  };
});
renderRun();
