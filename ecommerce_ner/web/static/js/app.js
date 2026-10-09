/**
 * E-Commerce NER Studio - Interactive Annotation & Active Learning Frontend
 */

let currentSample = null;
let currentSpans = [];
let activeLabel = 'BRAND';
let retrainPollTimer = null;
let playgroundDebounceTimer = null;

const LABEL_CONFIG = {
  BRAND: { name: 'BRAND', key: '1', color: '#6366F1' },
  PRODUCT_TYPE: { name: 'PRODUCT_TYPE', key: '2', color: '#10B981' },
  COMPATIBLE_DEVICE: { name: 'COMPATIBLE_DEVICE', key: '3', color: '#0EA5E9' },
  MATERIAL: { name: 'MATERIAL', key: '4', color: '#F59E0B' },
  COLOR_ATTR: { name: 'COLOR_ATTR', key: '5', color: '#EC4899' },
};

// Initialize Studio on DOM Load
document.addEventListener('DOMContentLoaded', () => {
  setupKeyboardShortcuts();
  loadStats();
  loadNextSample();
  loadActiveQueue();
  loadAnnotationsList();
});

// Toast Notifications
function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.innerText = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 250);
  }, 2800);
}

// Tab Switching
function switchTab(tabName) {
  document.querySelectorAll('.nav-tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(pane => pane.classList.remove('active'));

  const activeBtn = document.getElementById(`tab-btn-${tabName}`);
  const activePane = document.getElementById(`view-${tabName}`);
  if (activeBtn) activeBtn.classList.add('active');
  if (activePane) activePane.classList.add('active');

  if (tabName === 'queue') loadActiveQueue();
  if (tabName === 'analytics') loadAnnotationsList();
  if (tabName === 'retrain') loadStats();
}

// Keyboard Shortcuts
function setupKeyboardShortcuts() {
  window.addEventListener('keydown', (e) => {
    // Ignore when typing inside inputs
    if (['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;

    if (e.key === '1') selectActiveLabel('BRAND');
    else if (e.key === '2') selectActiveLabel('PRODUCT_TYPE');
    else if (e.key === '3') selectActiveLabel('COMPATIBLE_DEVICE');
    else if (e.key === '4') selectActiveLabel('MATERIAL');
    else if (e.key === '5') selectActiveLabel('COLOR_ATTR');
    else if (e.key === 'Enter') {
      e.preventDefault();
      submitAnnotation('approved');
    } else if (e.key === ' ' || e.code === 'Space') {
      e.preventDefault();
      skipSample();
    }
  });
}

// Select Active Label
function selectActiveLabel(label) {
  activeLabel = label;
  document.querySelectorAll('.label-btn').forEach(btn => {
    if (btn.dataset.label === label) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });
}

// Fetch Pipeline Stats
async function loadStats() {
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();

    document.getElementById('lbl-model-ver').innerText = `Model: ${data.model_version}`;
    document.getElementById('lbl-val-f1').innerText = `${(data.val_f1 * 100).toFixed(1)}%`;
    document.getElementById('card-val-f1').innerText = `${(data.val_f1 * 100).toFixed(2)}%`;
    document.getElementById('lbl-human-count').innerText = data.human_annotations_count;
    document.getElementById('card-human-count').innerText = data.human_annotations_count;

    if (data.is_training && !retrainPollTimer) {
      pollRetrainStatus();
    }
  } catch (err) {
    console.error('Failed to load stats:', err);
  }
}

// Load Next Sample to Annotate
async function loadNextSample(asin = null) {
  const canvas = document.getElementById('annotation-canvas');
  canvas.innerHTML = '<span style="color: var(--text-muted)">Loading sample...</span>';

  try {
    const url = asin ? `/api/sample/next?asin=${asin}` : '/api/sample/next';
    const res = await fetch(url);
    if (!res.ok) throw new Error('Sample fetch failed');
    currentSample = await res.json();

    // Populate metadata
    document.getElementById('meta-asin').innerText = `ASIN: ${currentSample.parent_asin || '--'}`;
    document.getElementById('meta-brand').innerText = currentSample.brand_hint || 'None';
    document.getElementById('meta-category').innerText = currentSample.category || 'General';
    const priceText = currentSample.price ? `$${currentSample.price}` : 'N/A';
    const ratingText = currentSample.rating ? `⭐ ${currentSample.rating}` : '';
    document.getElementById('meta-price-rating').innerText = `${priceText} ${ratingText}`.trim();

    // Populate 768d nearest neighbors
    renderSimilarProducts(currentSample.similar_products || []);
    renderJudgeVerdicts(currentSample.judge);

    // Load suggested spans
    currentSpans = [...(currentSample.suggested_spans || [])];
    renderCanvas();
  } catch (err) {
    canvas.innerHTML = '<span style="color: #EF4444">Failed to load product sample.</span>';
    console.error(err);
  }
}

// Render 768d Nearest Neighbors
function renderSimilarProducts(products) {
  const container = document.getElementById('similar-products-list');
  if (!products || products.length === 0) {
    container.innerHTML = '<div style="font-size: 12px; color: var(--text-muted);">No vector neighbors available</div>';
    return;
  }

  container.innerHTML = products.map(p => `
    <div class="similar-item" onclick="loadNextSample('${p.parent_asin}')">
      <div class="similar-title">${p.title.length > 60 ? p.title.slice(0, 60) + '...' : p.title}</div>
      <div class="similar-meta">
        <span>${p.brand || 'No Brand'}</span>
        <span style="color: #6EE7B7">Cos: ${p.similarity}</span>
      </div>
    </div>
  `).join('');
}

// Render the LLM Judge's per-span verdicts (review-queue items only)
const VERDICT_STYLE = {
  correct: ['✔', '#6EE7B7'], wrong_label: ['⇄', '#FBBF24'], wrong_boundary: ['↔', '#FBBF24'],
  not_entity: ['✘', '#F87171'], unjudged: ['?', 'var(--text-muted)'],
};

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function renderJudgeVerdicts(judge) {
  const card = document.getElementById('judge-card');
  const container = document.getElementById('judge-verdicts');
  if (!card || !container) return;
  if (!judge) {
    card.style.display = 'none';
    return;
  }
  card.style.display = '';
  if (judge.error) {
    container.innerHTML = `<div class="judge-note">Judge call failed: ${escapeHtml(judge.error)}</div>`;
    return;
  }
  const rows = (judge.verdicts || []).map(v => {
    const [icon, color] = VERDICT_STYLE[v.verdict] || VERDICT_STYLE.unjudged;
    let fix = '';
    if (v.verdict === 'wrong_label' && v.suggested_label) fix = ` → ${escapeHtml(v.suggested_label)}`;
    if (v.verdict === 'wrong_boundary') fix = ` → "${escapeHtml(v.suggested_text || '')}" ${escapeHtml(v.suggested_label || v.label)}`;
    return `<div class="judge-row">
        <span style="color:${color}">${icon}</span>
        <span class="judge-span">"${escapeHtml(v.text)}" <em>${escapeHtml(v.label)}</em>${fix}</span>
        ${v.rationale ? `<div class="judge-note">${escapeHtml(v.rationale)}</div>` : ''}
      </div>`;
  });
  const missing = (judge.missing || []).map(m =>
    `<div class="judge-row"><span style="color:#93C5FD">＋</span>
       <span class="judge-span">missing "${escapeHtml(m.text)}" <em>${escapeHtml(m.label)}</em></span></div>`);
  container.innerHTML = [
    `<div class="judge-note">${judge.agrees ? 'Judge agrees with the NER output.' : 'Judge disputes the NER output.'}
       ${judge.model ? `(${escapeHtml(judge.model)})` : ''}</div>`,
    ...rows, ...missing,
    (judge.suggested_entities || []).length ?
      '<button class="btn btn-secondary" style="margin-top:8px" onclick="acceptJudgeSuggestions()">Apply Judge fixes</button>' : '',
  ].join('');
}

// Replace the canvas spans with the Judge's corrected entity set
function acceptJudgeSuggestions() {
  const judge = currentSample && currentSample.judge;
  if (!judge || !judge.suggested_entities) return;
  const text = currentSample.title || '';
  currentSpans = judge.suggested_entities.map(([start, end, label]) => ({start, end, label, text: text.slice(start, end)}));
  renderCanvas();
  showToast('Applied Judge fixes — review before saving');
}

// Render Annotation Canvas with Highlighted Spans
function renderCanvas() {
  if (!currentSample || !currentSample.title) return;
  const text = currentSample.title;
  const canvas = document.getElementById('annotation-canvas');

  // Sort spans by start offset ascending, but keep the ORIGINAL array index
  // so removeSpan() splices the right entry even when currentSpans is unsorted
  // (e.g. after the user drag-selects a span earlier than existing ones).
  const sortedSpans = currentSpans
    .map((span, origIdx) => ({ ...span, _origIdx: origIdx }))
    .sort((a, b) => a.start - b.start);

  let html = '';
  let cursor = 0;

  for (let i = 0; i < sortedSpans.length; i++) {
    const span = sortedSpans[i];
    if (span.start > cursor) {
      html += escapeHtml(text.slice(cursor, span.start));
    }
    const spanText = escapeHtml(text.slice(span.start, span.end));
    const scoreBadge = span.score ? ` title="Confidence: ${(span.score * 100).toFixed(0)}%"` : '';
    html += `<span class="entity-mark" data-label="${span.label}" data-index="${span._origIdx}" onclick="removeSpan(${span._origIdx})"${scoreBadge}>`
          + `${spanText}`
          + `<span class="entity-type-badge">${span.label}</span>`
          + `<span class="entity-remove-btn">&times;</span>`
          + `</span>`;
    cursor = span.end;
  }

  if (cursor < text.length) {
    html += escapeHtml(text.slice(cursor));
  }

  canvas.innerHTML = html;
}

// Escape HTML utility
function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Handle Drag-to-Select Annotation
function handleTextSelection() {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed || !currentSample) return;

  const selectedText = selection.toString().trim();
  if (!selectedText) return;

  const titleText = currentSample.title;
  const rawIdx = titleText.indexOf(selectedText);
  if (rawIdx === -1) return;

  // Find exact start and end in title
  const start = rawIdx;
  const end = rawIdx + selectedText.length;

  // Filter overlapping spans
  currentSpans = currentSpans.filter(s => !(Math.max(start, s.start) < Math.min(end, s.end)));

  // Add new span
  currentSpans.push({
    start,
    end,
    label: activeLabel,
    text: selectedText,
    score: 1.0,
  });

  selection.removeAllRanges();
  renderCanvas();
  showToast(`Tagged "${selectedText}" as ${activeLabel}`);
}

// Remove Span on Click
function removeSpan(index) {
  if (index >= 0 && index < currentSpans.length) {
    const removed = currentSpans.splice(index, 1);
    renderCanvas();
    showToast(`Removed tag "${removed[0]?.text || ''}"`);
  }
}

// Accept Pre-extracted Model Suggestions
function acceptModelSuggestions() {
  if (!currentSample || !currentSample.suggested_spans) return;
  currentSpans = [...currentSample.suggested_spans];
  renderCanvas();
  showToast('Accepted model suggestions');
}

// Clear All Spans
function clearAllSpans() {
  currentSpans = [];
  renderCanvas();
  showToast('Cleared all entity spans');
}

// Skip Sample
function skipSample() {
  showToast('Skipped sample');
  loadNextSample();
}

// Submit Verified Annotation
async function submitAnnotation(action = 'approved') {
  if (!currentSample) return;

  const payload = {
    parent_asin: currentSample.parent_asin,
    text: currentSample.title,
    brand_hint: currentSample.brand_hint,
    category: currentSample.category,
    spans: currentSpans,
    action: action,
    purpose: currentSample.purpose || null,
  };

  try {
    const res = await fetch('/api/annotate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (res.ok) {
      showToast(`✔ Saved annotation (${currentSpans.length} entities)`, 'success');
      loadStats();
      loadNextSample();
    } else {
      showToast('Failed to save annotation', 'error');
    }
  } catch (err) {
    console.error('Error submitting annotation:', err);
    showToast('Network error submitting annotation', 'error');
  }
}

// Active Learning Queue Loader
async function loadActiveQueue() {
  const container = document.getElementById('queue-cards-container');
  try {
    const res = await fetch('/api/candidates');
    const candidates = await res.json();

    if (!candidates || candidates.length === 0) {
      container.innerHTML = '<div style="color: var(--text-muted); padding: 20px;">No candidates in queue. Click "Refresh Queue".</div>';
      return;
    }

    container.innerHTML = candidates.map(c => `
      <div class="queue-card" onclick="annotateQueueItem('${c.parent_asin}')">
        <div>
          <div class="queue-card-header">
            <span style="font-family: monospace; font-size: 11px; color: var(--text-muted);">${c.parent_asin}</span>
            <span class="queue-priority-badge">Priority ${(c.combined_priority * 100).toFixed(0)}%</span>
          </div>
          <div class="queue-card-title">${c.text}</div>
        </div>
        <div class="score-bar-group">
          <div class="score-bar-item">
            <span>Uncertainty</span>
            <div class="score-bar-track">
              <div class="score-bar-fill" style="width: ${c.uncertainty_score * 100}%; background: #F59E0B;"></div>
            </div>
            <span>${(c.uncertainty_score * 100).toFixed(0)}%</span>
          </div>
          <div class="score-bar-item">
            <span>768d Diversity</span>
            <div class="score-bar-track">
              <div class="score-bar-fill" style="width: ${c.diversity_score * 100}%; background: #EC4899;"></div>
            </div>
            <span>${(c.diversity_score * 100).toFixed(0)}%</span>
          </div>
        </div>
      </div>
    `).join('');
  } catch (err) {
    container.innerHTML = '<div style="color: #EF4444; padding: 20px;">Failed to load active queue.</div>';
    console.error(err);
  }
}

// Annotate specific item from Active Queue
function annotateQueueItem(asin) {
  switchTab('annotate');
  loadNextSample(asin);
}

// Refresh Active Queue
async function refreshActiveQueue() {
  showToast('Recomputing active learning ranking with 768d embeddings...');
  try {
    const res = await fetch('/api/candidates/refresh', { method: 'POST' });
    if (res.ok) {
      showToast('Queue refreshed with latest embedding diversity');
      loadActiveQueue();
    }
  } catch (err) {
    showToast('Failed to refresh queue', 'error');
  }
}

// Start Incremental Retraining
async function startRetraining() {
  const epochs = parseInt(document.getElementById('input-retrain-epochs').value, 10) || 6;
  const replayInput = parseFloat(document.getElementById('input-replay-ratio').value);
  const replayRatio = Number.isFinite(replayInput) ? replayInput : 0.8;
  const learnRate = parseFloat(document.getElementById('input-learn-rate').value) || 0.0005;

  const btn = document.getElementById('btn-trigger-retrain');
  btn.disabled = true;
  btn.innerText = 'Starting retraining...';

  try {
    const res = await fetch('/api/retrain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epochs, replay_ratio: replayRatio, learn_rate: learnRate }),
    });

    const data = await res.json();
    if (res.ok) {
      showToast('⚡ Retraining started in background!');
      pollRetrainStatus();
    } else {
      showToast(data.detail || 'Could not start retraining', 'error');
      btn.disabled = false;
      btn.innerHTML = '<span>⚡</span> Retrain Model on Human Annotations';
    }
  } catch (err) {
    showToast('Network error starting retraining', 'error');
    btn.disabled = false;
    btn.innerHTML = '<span>⚡</span> Retrain Model on Human Annotations';
  }
}

// Poll Retraining Status
function pollRetrainStatus() {
  const statusBox = document.getElementById('retrain-status-box');
  const statusText = document.getElementById('retrain-status-text');
  const epochText = document.getElementById('retrain-epoch-text');
  const progressBar = document.getElementById('retrain-progress-bar');
  const btn = document.getElementById('btn-trigger-retrain');

  statusBox.style.display = 'block';
  btn.disabled = true;

  if (retrainPollTimer) clearInterval(retrainPollTimer);

  retrainPollTimer = setInterval(async () => {
    try {
      const res = await fetch('/api/retrain/status');
      const data = await res.json();

      if (data.is_training) {
        statusText.innerText = 'Fine-tuning weights with Exemplar Replay Buffer...';
        epochText.innerText = `Progress: ${data.progress}%`;
        progressBar.style.width = `${Math.max(data.progress, 15)}%`;
      } else if (data.status === 'completed') {
        clearInterval(retrainPollTimer);
        retrainPollTimer = null;
        statusText.innerText = `✔ Retraining Complete! Version: ${data.latest_version}`;
        epochText.innerText = `Best Val F1: ${(data.best_f1 * 100).toFixed(2)}%`;
        progressBar.style.width = '100%';
        btn.disabled = false;
        btn.innerHTML = '<span>⚡</span> Retrain Model on Human Annotations';
        showToast(`🎉 Retraining Complete! F1: ${(data.best_f1 * 100).toFixed(2)}%`, 'success');
        loadStats();
      } else if (data.status === 'failed') {
        clearInterval(retrainPollTimer);
        retrainPollTimer = null;
        statusText.innerText = `❌ Failed: ${data.error}`;
        progressBar.style.background = '#EF4444';
        btn.disabled = false;
        btn.innerHTML = '<span>⚡</span> Retrain Model on Human Annotations';
        showToast('Retraining failed', 'error');
      }
    } catch (err) {
      console.error('Retrain status polling error:', err);
    }
  }, 1200);
}

// Live Playground Presets
function loadPlaygroundPreset(index) {
  const presets = {
    1: 'MMOBIEL Earspeaker Light Sensor Flex Cable Incl Mic Compatible with iPhone Xs Max 6.5 inch incl. Screwdrivers',
    2: 'Bastmei for OnePlus 7T Case Extremely Light Ultra Thin, Super Slim Hard PC Cover Case for OnePlus 7T (Matte Black)',
    3: 'WSKEN for Samsung Galaxy Z Fold 4 Camera Lens Protector Case Cover, Anti Scratch HD Tempered Metal Glass',
  };
  document.getElementById('playground-text-input').value = presets[index] || '';
  runPlaygroundInference();
}

function debouncePlayground() {
  clearTimeout(playgroundDebounceTimer);
  playgroundDebounceTimer = setTimeout(runPlaygroundInference, 300);
}

async function runPlaygroundInference() {
  const text = document.getElementById('playground-text-input').value.trim();
  const resultsContainer = document.getElementById('playground-results-container');
  if (!text) {
    resultsContainer.innerHTML = '<span style="color: var(--text-muted)">Type above to see extracted entities.</span>';
    return;
  }

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();

    if (!data.entities || data.entities.length === 0) {
      resultsContainer.innerHTML = `<span style="color: var(--text-muted)">No entities detected in: "${escapeHtml(text)}"</span>`;
      return;
    }

    // Highlight text with extracted entity tags
    const sorted = [...data.entities].sort((a, b) => a.start_char - b.start_char);
    let html = '';
    let cursor = 0;
    for (const ent of sorted) {
      if (ent.start_char > cursor) {
        html += escapeHtml(text.slice(cursor, ent.start_char));
      }
      const entText = escapeHtml(text.slice(ent.start_char, ent.end_char));
      const scorePct = ent.score ? ` ${(ent.score * 100).toFixed(0)}%` : '';
      html += `<span class="entity-mark" data-label="${ent.label}">`
            + `${entText}`
            + `<span class="entity-type-badge">${ent.label}${scorePct}</span>`
            + `</span>`;
      cursor = ent.end_char;
    }
    if (cursor < text.length) {
      html += escapeHtml(text.slice(cursor));
    }

    resultsContainer.innerHTML = html;
  } catch (err) {
    console.error('Playground error:', err);
  }
}

// Load Human Annotations Table in Analytics
async function loadAnnotationsList() {
  const tbody = document.getElementById('human-annotations-tbody');
  try {
    const res = await fetch('/api/annotations');
    const list = await res.json();

    if (!list || list.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">No human annotations submitted yet. Start tagging in the Annotate tab!</td></tr>';
      return;
    }

    tbody.innerHTML = list.map(item => {
      const timeStr = item.timestamp ? new Date(item.timestamp * 1000).toLocaleString() : '--';
      const entitiesCount = item.entities ? item.entities.length : 0;
      const snippet = item.text.length > 70 ? item.text.slice(0, 70) + '...' : item.text;
      return `
        <tr>
          <td style="font-family: monospace; color: #A5B4FC;">${item.parent_asin || '--'}</td>
          <td>${snippet}</td>
          <td><span class="metric-pill">${entitiesCount} entities</span></td>
          <td><span class="status-badge" style="display: inline-flex;">${item.action || 'approved'}</span></td>
          <td style="color: var(--text-muted); font-size: 12px;">${timeStr}</td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    console.error('Failed to load annotations table:', err);
  }
}

// Export Human Annotations JSON
async function exportAnnotationsJSON() {
  try {
    const res = await fetch('/api/annotations');
    const data = await res.json();
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `human_annotations_${new Date().toISOString().slice(0,10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Downloaded human_annotations.json');
  } catch (err) {
    showToast('Export failed', 'error');
  }
}
