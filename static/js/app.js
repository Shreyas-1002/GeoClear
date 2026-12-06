/**
 * GeoClear Frontend Application Logic
 * Reactive Single Page Architecture with REST API Communication
 */

document.addEventListener('DOMContentLoaded', () => {

  // Per-tab session isolation token
  function getSessionId() {
    let sid = sessionStorage.getItem('geoclear_session_id');
    if (!sid) {
      sid = (typeof crypto !== 'undefined' && crypto.randomUUID)
        ? crypto.randomUUID()
        : `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
      sessionStorage.setItem('geoclear_session_id', sid);
    }
    return sid;
  }

  const SESSION_ID = getSessionId();

  function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set('X-GeoClear-Session', SESSION_ID);
    return fetch(url, { ...options, headers });
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // Global State in Frontend
  const state = {
    activeView: 'home',
    activeIngestTab: 'tab-local',
    selectedModelId: 'ecrformer',
    comparisonMode: 'cloudy-recon',
    liveInferenceEnabled: true,
    liveModels: { ecrformer: true, dsen2_cr: true },
    isPrecomputedDemo: false,
    currentPreviews: {
      cloudy: null,
      sar: null,
      recon: null,
      ref: null,
    },
    activeBandIndex: 3, // Default to B4 (Red)
    bandsList: [],
    sliderPos: 50, // Percentage
    isDraggingSlider: false,
  };

  // DOM Elements
  const navItems = document.querySelectorAll('.nav-item');
  const viewSections = document.querySelectorAll('.view-section');
  const statusDot = document.getElementById('status-dot');
  const headerDatasetLabel = document.getElementById('header-dataset-label');
  const headerModelLabel = document.getElementById('header-model-label');
  const inferenceModelIndicator = document.getElementById('inference-model-indicator');
  const liveModeBanner = document.getElementById('live-mode-banner');
  const demoModeBanner = document.getElementById('demo-mode-banner');

  // Comparison Slider Elements
  const sliderContainer = document.getElementById('slider-container');
  const compHandle = document.getElementById('comp-handle');
  const compOverlay = document.getElementById('comp-overlay');
  const compBaseImg = document.getElementById('comp-base-img');
  const compOverlayImg = document.getElementById('comp-overlay-img');
  const badgeLeftLabel = document.getElementById('badge-left-label');
  const badgeRightLabel = document.getElementById('badge-right-label');

  // Preview Grid Elements
  const gridCloudyImg = document.getElementById('grid-cloudy-img');
  const gridSarImg = document.getElementById('grid-sar-img');
  const gridReconImg = document.getElementById('grid-recon-img');
  const gridRefImg = document.getElementById('grid-ref-img');
  const refCaptionText = document.getElementById('ref-caption-text');

  // Telemetry HUD Elements
  const telemetryHud = document.getElementById('telemetry-hud');
  const hudLatency = document.getElementById('hud-latency');
  const hudDevice = document.getElementById('hud-device');
  const hudRange = document.getElementById('hud-range');
  const hudFinite = document.getElementById('hud-finite');
  const inferenceSpinner = document.getElementById('inference-spinner');
  const runArtifactsNotif = document.getElementById('run-artifacts-notification');
  const savedPathsList = document.getElementById('saved-paths-list');

  // Metrics Elements
  const kpiMae = document.getElementById('kpi-mae');
  const kpiRmse = document.getElementById('kpi-rmse');
  const kpiPsnr = document.getElementById('kpi-psnr');
  const kpiSsim = document.getElementById('kpi-ssim');
  const perBandTableBody = document.getElementById('per-band-table-body');
  const metricsUnavailNotice = document.getElementById('metrics-unavail-notice');
  const metricsKpiGrid = document.getElementById('metrics-kpi-grid');
  const perBandErrorSection = document.getElementById('per-band-error-section');

  // Band Explorer Elements
  const bandPillsBar = document.getElementById('band-pills-bar');
  const bandPreviewImg = document.getElementById('band-preview-img');
  const bandSpecTitle = document.getElementById('band-spec-title');
  const bandSpecDesc = document.getElementById('band-spec-desc');
  const bandSpecWl = document.getElementById('band-spec-wl');
  const bandSpecGsd = document.getElementById('band-spec-gsd');
  const bandSpecMin = document.getElementById('band-spec-min');
  const bandSpecMax = document.getElementById('band-spec-max');
  const bandSpecMean = document.getElementById('band-spec-mean');

  // Wire export download links with current tab's session_id
  ['npz', 'png', 'manifest', 'report'].forEach(kind => {
    const el = document.getElementById(`link-export-${kind}`);
    if (el) {
      el.href = `/api/export/${kind}?session_id=${encodeURIComponent(SESSION_ID)}`;
    }
  });


  // =========================================================================
  // 1. Navigation Controller
  // =========================================================================
  function navigateTo(viewId) {
    state.activeView = viewId;
    navItems.forEach(item => {
      item.classList.toggle('active', item.getAttribute('data-view') === viewId);
    });

    viewSections.forEach(section => {
      section.classList.toggle('active', section.id === `view-${viewId}`);
    });

    if ((viewId === 'visuals' || viewId === 'metrics') && state.currentPreviews.recon) {
      loadBandExplorer();
    }

    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  navItems.forEach(item => {
    item.addEventListener('click', () => {
      navigateTo(item.getAttribute('data-view'));
    });
  });


  // =========================================================================
  // 2. Ingestion Tabs Controller
  // =========================================================================
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabPanes = document.querySelectorAll('.tab-pane');

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-tab');
      state.activeIngestTab = targetId;

      tabBtns.forEach(b => b.classList.toggle('active', b === btn));
      tabPanes.forEach(pane => {
        pane.style.display = (pane.id === targetId) ? 'block' : 'none';
      });
    });
  });


  // =========================================================================
  // 3. API Actions: Ingestion & Genuine Precomputed Demonstrations
  // =========================================================================

  // Inspect Local Folder
  const btnInspectLocal = document.getElementById('btn-inspect-local');
  const localInspectResults = document.getElementById('local-inspect-results');
  const inspectValidBadge = document.getElementById('inspect-valid-badge');
  const inspectFilesGrid = document.getElementById('inspect-files-grid');
  const inspectManifestDetails = document.getElementById('inspect-manifest-details');

  if (btnInspectLocal) {
    btnInspectLocal.addEventListener('click', async () => {
      const folder = document.getElementById('input-local-dir').value.trim();
      btnInspectLocal.disabled = true;
      btnInspectLocal.textContent = 'Inspecting...';

      try {
        const formData = new FormData();
        formData.append('folder_path', folder);
        const res = await apiFetch('/api/ingest/inspect_local', { method: 'POST', body: formData });
        const data = await res.json();

        localInspectResults.style.display = 'block';
        if (!res.ok) {
          inspectValidBadge.className = 'tag-badge';
          inspectValidBadge.style.color = '#f87171';
          inspectValidBadge.textContent = '❌ Access Restricted';
          inspectFilesGrid.innerHTML = '';
          inspectManifestDetails.innerHTML = `<span style="color: #f87171;">${escapeHtml(data.detail || 'Error inspecting directory.')}</span>`;
          return;
        }

        if (data.is_valid) {
          inspectValidBadge.className = 'tag-badge';
          inspectValidBadge.style.color = '#34d399';
          inspectValidBadge.textContent = '✅ Metadata Verified';
        } else {
          inspectValidBadge.className = 'tag-badge';
          inspectValidBadge.style.color = '#f87171';
          inspectValidBadge.textContent = '❌ Validation Issues';
        }

        inspectFilesGrid.innerHTML = `
          <div style="font-size: 0.8rem; padding: 6px; background: rgba(0,0,0,0.3); border-radius: 4px;">
            <div style="color: var(--text-dim);">SAR File (2-band):</div>
            <strong style="color: ${data.sar_file ? '#38bdf8' : '#f87171'}">${escapeHtml(data.sar_file) || 'Missing'}</strong>
          </div>
          <div style="font-size: 0.8rem; padding: 6px; background: rgba(0,0,0,0.3); border-radius: 4px;">
            <div style="color: var(--text-dim);">Optical File (13-band):</div>
            <strong style="color: ${data.opt_file ? '#38bdf8' : '#f87171'}">${escapeHtml(data.opt_file) || 'Missing'}</strong>
          </div>
          <div style="font-size: 0.8rem; padding: 6px; background: rgba(0,0,0,0.3); border-radius: 4px;">
            <div style="color: var(--text-dim);">Clear Reference:</div>
            <strong style="color: ${data.ref_file ? '#a5b4fc' : '#94a3b8'}">${escapeHtml(data.ref_file) || 'None (Evaluation Disabled)'}</strong>
          </div>
        `;

        if (data.manifest) {
          inspectManifestDetails.innerHTML = `
            <strong>Provenance Manifest:</strong> Dataset: <code>${escapeHtml(data.manifest.dataset_name)}</code> | 
            Location: <code>${escapeHtml(data.manifest.location)}</code> | CRS: <code>${escapeHtml(data.manifest.crs)}</code> | 
            Target Cloudy Date: <code>${escapeHtml(data.manifest.s2_sensing_date)}</code> | 
            Clear Reference Date: <code>${escapeHtml(data.manifest.reference_date)}</code>
          `;
        } else if (data.message) {
          inspectManifestDetails.innerHTML = `<span style="color: var(--text-dim);">${escapeHtml(data.message)}</span>`;
        } else {
          inspectManifestDetails.innerHTML = '<span style="color: var(--text-dim);">No manifest.csv or manifest.json in folder.</span>';
        }
      } catch (err) {
        alert('Failed to inspect local folder: ' + err.message);
      } finally {
        btnInspectLocal.disabled = false;
        btnInspectLocal.textContent = '🔍 Inspect Folder';
      }
    });
  }

  // Load Validated Local Patch
  const btnLoadLocal = document.getElementById('btn-load-local');
  if (btnLoadLocal) {
    btnLoadLocal.addEventListener('click', async () => {
      const folder = document.getElementById('input-local-dir').value.trim();
      btnLoadLocal.disabled = true;
      btnLoadLocal.textContent = 'Loading...';

      try {
        const formData = new FormData();
        formData.append('folder_path', folder);
        const res = await apiFetch('/api/ingest/load_local', { method: 'POST', body: formData });
        const data = await res.json();

        if (res.ok && data.status === 'success') {
          updateLoadedDataState(data);
          alert(`Successfully loaded real satellite patch: ${data.dataset_title}`);
        } else {
          alert('Error: ' + (data.detail || 'Could not load local patch.'));
        }
      } catch (err) {
        alert('Failed to load local patch: ' + err.message);
      } finally {
        btnLoadLocal.disabled = false;
        btnLoadLocal.textContent = '📥 Load Validated Patch';
      }
    });
  }

  // Load Synthetic Demo Patch
  const btnGenSynthetic = document.getElementById('btn-generate-synthetic');
  const btnQuickSynthetic = document.getElementById('btn-quick-load-synthetic');

  async function loadSyntheticPatch() {
    try {
      const res = await apiFetch('/api/ingest/synthetic', { method: 'POST' });
      const data = await res.json();
      if (res.ok && data.status === 'success') {
        updateLoadedDataState(data);
        alert('Loaded multi-band synthetic demonstration patch (128x128)!');
      } else {
        alert('Error: ' + (data.detail || 'Could not generate synthetic patch.'));
      }
    } catch (err) {
      alert('Error generating synthetic patch: ' + err.message);
    }
  }

  if (btnGenSynthetic) btnGenSynthetic.addEventListener('click', loadSyntheticPatch);
  if (btnQuickSynthetic) btnQuickSynthetic.addEventListener('click', loadSyntheticPatch);

  // Genuine Precomputed Demonstration Loader (Munich & Mumbai Dadar)
  async function loadPrecomputedDemo(city, modelId, shouldNavigate = true) {
    try {
      const formData = new FormData();
      formData.append('city', city);
      formData.append('model_id', modelId);
      const res = await apiFetch('/api/demo/load', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok || data.status !== 'success') {
        throw new Error(data.detail || 'Could not load precomputed demonstration.');
      }

      state.isPrecomputedDemo = true;
      state.selectedModelId = data.model_id;
      syncModelCardsUI(data.model_id);

      headerDatasetLabel.textContent = data.dataset_title;
      statusDot.className = 'status-indicator ready';

      state.currentPreviews.cloudy = data.cloudy_preview;
      state.currentPreviews.sar = data.sar_preview;
      state.currentPreviews.recon = data.reconstructed_preview;
      state.currentPreviews.ref = data.ref_preview;

      if (gridCloudyImg) gridCloudyImg.src = data.cloudy_preview || '';
      if (gridSarImg) gridSarImg.src = data.sar_preview || '';
      if (gridReconImg) gridReconImg.src = data.reconstructed_preview || '';
      if (gridRefImg && data.ref_preview) {
        gridRefImg.src = data.ref_preview;
        refCaptionText.textContent = 'Clear optical scene for evaluation (temporally offset proxy; not simultaneous ground truth).';
      }

      if (demoModeBanner) {
        demoModeBanner.style.display = 'block';
        demoModeBanner.innerHTML = `
          <strong>Precomputed Experimental Demonstration:</strong> Viewing genuine offline experimental output for
          <strong>${escapeHtml(data.city_label)}</strong> using <strong>${escapeHtml(data.model_name)}</strong>
          (captured offline on ${escapeHtml(data.timestamp_utc || 'archived run')}; not newly executed live inference).
        `;
      }

      if (telemetryHud) telemetryHud.style.display = 'grid';
      if (hudLatency) hudLatency.textContent = `${data.latency_ms} ms (offline)`;
      if (hudDevice) hudDevice.textContent = data.device;
      if (hudRange) hudRange.textContent = `[${data.output_min}, ${data.output_max}]`;
      if (hudFinite) hudFinite.textContent = data.finite_valid ? '✅ Valid' : '❌ Error';

      updateMetricsUI(data.metrics);
      updateComparisonSlider();
      await loadBandExplorer();

      if (shouldNavigate) {
        navigateTo('visuals');
      }
    } catch (err) {
      alert('Failed to load precomputed demonstration: ' + err.message);
    }
  }

  // Wire CTA & Demo/Local Navigation Buttons
  const ctaExploreDemos = document.getElementById('btn-cta-explore-demos');
  const ctaRunLocal = document.getElementById('btn-cta-run-local');
  const btnInferenceRunLocal = document.getElementById('btn-inference-run-local');
  const publicDemoBanner = document.getElementById('public-demo-banner');
  const ingestDemoNotice = document.getElementById('ingest-demo-notice');
  const heroModeBadge = document.getElementById('hero-mode-badge');
  const sidebarExecMode = document.getElementById('sidebar-exec-mode');
  const btnQuickReconstructLabel = document.getElementById('btn-quick-reconstruct-label');
  const btnRunInferenceLabel = document.getElementById('btn-run-inference-label');

  if (ctaExploreDemos) {
    ctaExploreDemos.addEventListener('click', () => navigateTo('benchmarks'));
  }
  if (ctaRunLocal) {
    ctaRunLocal.addEventListener('click', () => navigateTo('local-setup'));
  }
  if (btnInferenceRunLocal) {
    btnInferenceRunLocal.addEventListener('click', () => navigateTo('local-setup'));
  }

  // Wire Preset & Benchmark Exploration Buttons
  const demoTriggers = [
    ['btn-preset-mumbai', 'mumbai', 'ecrformer'],
    ['btn-preset-mumbai-dsen2', 'mumbai', 'dsen2_cr'],
    ['btn-preset-munich', 'munich', 'ecrformer'],
    ['btn-preset-munich-dsen2', 'munich', 'dsen2_cr'],
    ['btn-bench-mumbai-ecr', 'mumbai', 'ecrformer'],
    ['btn-bench-mumbai-dsen2', 'mumbai', 'dsen2_cr'],
    ['btn-bench-munich-ecr', 'munich', 'ecrformer'],
    ['btn-bench-munich-dsen2', 'munich', 'dsen2_cr'],
  ];
  demoTriggers.forEach(([elId, city, modelId]) => {
    const el = document.getElementById(elId);
    if (el) {
      el.addEventListener('click', () => loadPrecomputedDemo(city, modelId, true));
    }
  });

  // Browser Upload
  const btnSubmitUpload = document.getElementById('btn-submit-upload');
  if (btnSubmitUpload) {
    btnSubmitUpload.addEventListener('click', async () => {
      if (!state.liveInferenceEnabled) {
        alert('Hosted live reconstruction is disabled on this public demonstration instance. Please open "Run GeoClear Locally" to process your own Sentinel-1/2 imagery.');
        navigateTo('local-setup');
        return;
      }

      const s1 = document.getElementById('upload-sar-file').files[0];
      const s2 = document.getElementById('upload-opt-file').files[0];
      const ref = document.getElementById('upload-ref-file').files[0];

      if (!s1 || !s2) {
        alert('Please select both Sentinel-1 SAR and Sentinel-2 Optical raster files.');
        return;
      }

      btnSubmitUpload.disabled = true;
      btnSubmitUpload.textContent = 'Uploading & Validating...';

      try {
        const formData = new FormData();
        formData.append('sar_file', s1);
        formData.append('opt_file', s2);
        if (ref) formData.append('ref_file', ref);

        const res = await apiFetch('/api/ingest/upload', { method: 'POST', body: formData });
        const data = await res.json();

        if (res.ok && data.status === 'success') {
          updateLoadedDataState(data);
          alert('Successfully uploaded and validated satellite rasters!');
        } else {
          alert('Upload failed: ' + (data.detail || 'Validation error'));
        }
      } catch (err) {
        alert('Error uploading rasters: ' + err.message);
      } finally {
        btnSubmitUpload.disabled = false;
        btnSubmitUpload.textContent = 'Upload & Ingest Rasters';
      }
    });
  }

  // Update App State on Live Data Load
  function updateLoadedDataState(data) {
    state.isPrecomputedDemo = false;
    headerDatasetLabel.textContent = data.dataset_title || 'Dataset Active';
    statusDot.className = 'status-indicator ready';
    if (demoModeBanner) demoModeBanner.style.display = 'none';

    state.currentPreviews.cloudy = data.cloudy_preview;
    state.currentPreviews.sar = data.sar_preview;
    state.currentPreviews.ref = data.ref_preview;
    state.currentPreviews.recon = null; // Clear prior reconstruction
    state.bandsList = [];

    if (gridCloudyImg && data.cloudy_preview) gridCloudyImg.src = data.cloudy_preview;
    if (gridSarImg && data.sar_preview) gridSarImg.src = data.sar_preview;
    if (gridReconImg) gridReconImg.src = '';
    if (gridRefImg && data.ref_preview) {
      gridRefImg.src = data.ref_preview;
      refCaptionText.textContent = 'Clear optical scene for evaluation (temporally offset proxy; not simultaneous ground truth).';
    } else if (gridRefImg) {
      gridRefImg.src = '';
      refCaptionText.textContent = 'No clear reference provided (Quantitative evaluation metrics disabled).';
    }

    if (telemetryHud) telemetryHud.style.display = 'none';
    if (runArtifactsNotif) runArtifactsNotif.style.display = 'none';
    updateMetricsUI(null);
    updateComparisonSlider();
  }


  // =========================================================================
  // 3B. Compatibility Declaration Evaluation
  // =========================================================================
  const btnRecheckCompat = document.getElementById('btn-recheck-compat');
  const compatResultsBox = document.getElementById('compat-results-box');

  if (btnRecheckCompat && compatResultsBox) {
    btnRecheckCompat.addEventListener('click', async () => {
      const hasS2 = document.getElementById('decl-s2')?.checked ?? true;
      const hasS1 = document.getElementById('decl-s1')?.checked ?? true;
      const bandsEl = document.querySelector('input[name="decl-bands"]:checked');
      const bandsVal = bandsEl ? bandsEl.value : '13';
      const sarVv = document.getElementById('decl-vv')?.checked ?? true;
      const sarVh = document.getElementById('decl-vh')?.checked ?? true;
      const hasRef = document.getElementById('decl-ref')?.checked ?? false;
      const dimVal = document.getElementById('decl-dim')?.value || '256';

      const formData = new FormData();
      formData.append('has_s1', String(hasS1));
      formData.append('has_s2', String(hasS2));
      formData.append('optical_bands', bandsVal);
      formData.append('sar_vv', String(sarVv));
      formData.append('sar_vh', String(sarVh));
      formData.append('temporal_count', '1');
      formData.append('has_reference', String(hasRef));
      formData.append('height', dimVal);
      formData.append('width', dimVal);

      try {
        const res = await apiFetch('/api/declare', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) {
          compatResultsBox.innerHTML = `<div style="color: #f87171; font-size: 0.85rem;">❌ ${escapeHtml(data.detail || 'Invalid declaration')}</div>`;
          return;
        }

        const compatHtml = (data.compatible || []).map(m => {
          const status = m.is_executable ? 'Input Compatible & Executable' : 'Input Compatible (Checkpoint Absent on Host)';
          const color = m.is_executable ? '#38bdf8' : '#fbbf24';
          return `<span class="tag-badge" style="color: ${color};">${escapeHtml(m.display_name)}: ${status}</span>`;
        }).join('');

        const incompatHtml = (data.incompatible || []).map(m => {
          const reason = (m.reasons && m.reasons[0]) ? m.reasons[0] : 'Incompatible inputs';
          return `<div style="font-size: 0.8rem; color: #f87171; margin-top: 6px;">• <strong>${escapeHtml(m.display_name)}:</strong> ${escapeHtml(reason)}</div>`;
        }).join('');

        compatResultsBox.innerHTML = `
          <div style="font-size: 0.85rem; color: ${data.compatible_count > 0 ? 'var(--accent-emerald)' : '#f87171'}; font-weight: 600;">
            ${data.compatible_count > 0 ? '✅' : '❌'} ${data.compatible_count} Compatible Model(s), ${data.incompatible_count} Excluded:
          </div>
          <div style="display: flex; gap: 10px; margin-top: 8px; flex-wrap: wrap;">${compatHtml}</div>
          ${incompatHtml}
        `;
      } catch (err) {
        compatResultsBox.innerHTML = `<div style="color: #f87171; font-size: 0.85rem;">Error evaluating compatibility: ${escapeHtml(err.message)}</div>`;
      }
    });
  }


  // =========================================================================
  // 4. Model Selection Controller
  // =========================================================================
  const modelCards = document.querySelectorAll('.model-card-item');

  function syncModelCardsUI(modelId) {
    modelCards.forEach(c => {
      const isSel = c.getAttribute('data-model') === modelId;
      c.classList.toggle('selected', isSel);
      const btn = c.querySelector('.btn-select-model');
      if (btn) {
        btn.textContent = isSel ? 'Active Model' : 'Select Model';
        btn.className = `btn ${isSel ? 'btn-primary' : 'btn-secondary'} btn-sm btn-select-model`;
      }
    });

    const displayName = modelId === 'ecrformer' ? 'ECRformer-Light' : 'DSen2-CR (CARL)';
    headerModelLabel.textContent = displayName;
    if (inferenceModelIndicator) {
      inferenceModelIndicator.innerHTML = `Model: <strong>${displayName}</strong>`;
    }
  }

  modelCards.forEach(card => {
    card.addEventListener('click', async () => {
      const modelId = card.getAttribute('data-model');
      try {
        const formData = new FormData();
        formData.append('model_id', modelId);
        const res = await apiFetch('/api/models/select', { method: 'POST', body: formData });
        const data = await res.json();

        if (res.ok && data.status === 'success') {
          state.selectedModelId = modelId;
          syncModelCardsUI(modelId);
        }
      } catch (err) {
        console.error('Failed to select model:', err);
      }
    });
  });


  // =========================================================================
  // 5. Reconstruction / Live Inference Trigger
  // =========================================================================
  const btnRunInference = document.getElementById('btn-run-inference');
  const btnQuickReconstruct = document.getElementById('btn-quick-reconstruct');

  async function executeReconstruction() {
    if (!state.liveInferenceEnabled) {
      alert('Live inference is disabled in Demonstration-Only hosting mode. Opening the genuine precomputed Munich & Mumbai demonstrations instead.');
      navigateTo('benchmarks');
      return;
    }

    if (state.isPrecomputedDemo || !state.currentPreviews.cloudy) {
      alert('Please load live satellite arrays (Local Patch, Synthetic, or Browser Upload) before running live inference.');
      navigateTo('input');
      return;
    }

    if (btnRunInference) btnRunInference.disabled = true;
    if (btnQuickReconstruct) btnQuickReconstruct.disabled = true;
    if (inferenceSpinner) inferenceSpinner.style.display = 'flex';
    statusDot.className = 'status-indicator running';

    try {
      const formData = new FormData();
      formData.append('model_id', state.selectedModelId);

      const res = await apiFetch('/api/reconstruct', { method: 'POST', body: formData });
      const data = await res.json();

      if (!res.ok || data.status !== 'success') {
        throw new Error(data.detail || 'Inference failed');
      }

      state.isPrecomputedDemo = false;
      if (demoModeBanner) demoModeBanner.style.display = 'none';
      state.currentPreviews.recon = data.reconstructed_preview;
      if (gridReconImg) gridReconImg.src = data.reconstructed_preview;

      if (telemetryHud) telemetryHud.style.display = 'grid';
      if (hudLatency) hudLatency.textContent = `${data.latency_ms} ms`;
      if (hudDevice) hudDevice.textContent = data.device;
      if (hudRange) hudRange.textContent = `[${data.output_min}, ${data.output_max}]`;
      if (hudFinite) hudFinite.textContent = data.finite_valid ? '✅ Valid' : '❌ Error';

      if (data.saved_paths && runArtifactsNotif && savedPathsList) {
        runArtifactsNotif.style.display = 'block';
        savedPathsList.innerHTML = Object.entries(data.saved_paths)
          .map(([k, v]) => `<div>&bull; <strong>${escapeHtml(k)}:</strong> ${escapeHtml(v)}</div>`)
          .join('');
      } else if (runArtifactsNotif) {
        runArtifactsNotif.style.display = 'none';
      }

      updateMetricsUI(data.metrics);
      updateComparisonSlider();
      await loadBandExplorer();

      statusDot.className = 'status-indicator ready';
      navigateTo('visuals');

    } catch (err) {
      alert('Inference execution notice: ' + err.message);
      statusDot.className = 'status-indicator';
    } finally {
      if (btnRunInference) btnRunInference.disabled = false;
      if (btnQuickReconstruct) btnQuickReconstruct.disabled = false;
      if (inferenceSpinner) inferenceSpinner.style.display = 'none';
    }
  }

  if (btnRunInference) btnRunInference.addEventListener('click', executeReconstruction);
  if (btnQuickReconstruct) btnQuickReconstruct.addEventListener('click', executeReconstruction);


  // =========================================================================
  // 6. Interactive Before / After Comparison Slider
  // =========================================================================
  const compModeBtns = document.querySelectorAll('.comp-mode-btn');

  compModeBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      compModeBtns.forEach(b => b.classList.toggle('active', b === btn));
      state.comparisonMode = btn.getAttribute('data-mode');
      updateComparisonSlider();
    });
  });

  function updateComparisonSlider() {
    if (!compBaseImg || !compOverlayImg) return;

    const recon = state.currentPreviews.recon || state.currentPreviews.cloudy;
    compBaseImg.src = recon || '';

    if (state.comparisonMode === 'cloudy-recon') {
      compOverlayImg.src = state.currentPreviews.cloudy || '';
      badgeLeftLabel.textContent = 'Input Cloudy Optical';
      badgeRightLabel.textContent = 'Reconstructed Optical Imagery';
    } else if (state.comparisonMode === 'sar-recon') {
      compOverlayImg.src = state.currentPreviews.sar || '';
      badgeLeftLabel.textContent = 'Sentinel-1 SAR (Radar)';
      badgeRightLabel.textContent = 'Reconstructed Optical Imagery';
    } else if (state.comparisonMode === 'ref-recon') {
      compOverlayImg.src = state.currentPreviews.ref || state.currentPreviews.cloudy || '';
      badgeLeftLabel.textContent = 'Clear Optical Reference (Proxy)';
      badgeRightLabel.textContent = 'Reconstructed Optical Imagery';
    }

    setSliderPosition(state.sliderPos);
  }

  function setSliderPosition(percent) {
    state.sliderPos = Math.max(0, Math.min(100, percent));
    if (compOverlay) compOverlay.style.width = `${state.sliderPos}%`;
    if (compHandle) compHandle.style.left = `${state.sliderPos}%`;
  }

  if (sliderContainer) {
    function handleSliderMove(e) {
      if (!state.isDraggingSlider) return;
      const rect = sliderContainer.getBoundingClientRect();
      const clientX = e.clientX || (e.touches && e.touches[0].clientX) || 0;
      const x = clientX - rect.left;
      const percent = (x / rect.width) * 100;
      setSliderPosition(percent);
    }

    sliderContainer.addEventListener('mousedown', (e) => {
      state.isDraggingSlider = true;
      handleSliderMove(e);
    });

    window.addEventListener('mousemove', handleSliderMove);
    window.addEventListener('mouseup', () => { state.isDraggingSlider = false; });

    sliderContainer.addEventListener('touchstart', (e) => {
      state.isDraggingSlider = true;
      handleSliderMove(e);
    });

    window.addEventListener('touchmove', handleSliderMove);
    window.addEventListener('touchend', () => { state.isDraggingSlider = false; });
  }


  // =========================================================================
  // 7. 13-Band Multispectral Explorer
  // =========================================================================
  async function loadBandExplorer() {
    try {
      const res = await apiFetch('/api/bands');
      if (!res.ok) return;
      const data = await res.json();
      if (data.status !== 'success' || !data.bands) return;

      state.bandsList = data.bands;
      renderBandPills();
      selectBand(state.activeBandIndex);
    } catch (err) {
      console.warn('Could not load multispectral bands:', err);
    }
  }

  function renderBandPills() {
    if (!bandPillsBar) return;
    bandPillsBar.innerHTML = '';

    state.bandsList.forEach((band, idx) => {
      const pill = document.createElement('div');
      pill.className = `band-pill ${idx === state.activeBandIndex ? 'active' : ''}`;
      pill.textContent = band.band_code;
      pill.title = `${band.band_code}: ${band.description} (${band.wavelength})`;
      pill.addEventListener('click', () => {
        selectBand(idx);
      });
      bandPillsBar.appendChild(pill);
    });
  }

  function selectBand(idx) {
    state.activeBandIndex = idx;
    const band = state.bandsList[idx];
    if (!band) return;

    document.querySelectorAll('.band-pill').forEach((p, i) => {
      p.classList.toggle('active', i === idx);
    });

    if (bandPreviewImg) bandPreviewImg.src = band.image;
    if (bandSpecTitle) bandSpecTitle.textContent = `${band.band_code} — ${band.description}`;
    if (bandSpecDesc) bandSpecDesc.textContent = `Spectral channel: ${band.description} at ${band.wavelength}.`;
    if (bandSpecWl) bandSpecWl.textContent = band.wavelength;
    if (bandSpecGsd) bandSpecGsd.textContent = band.gsd;
    if (bandSpecMin) bandSpecMin.textContent = band.min;
    if (bandSpecMax) bandSpecMax.textContent = band.max;
    if (bandSpecMean) bandSpecMean.textContent = band.mean;
  }


  // =========================================================================
  // 8. Evaluation Metrics Visualizer
  // =========================================================================
  function updateMetricsUI(metrics) {
    if (!metrics) {
      if (metricsUnavailNotice) metricsUnavailNotice.style.display = 'block';
      if (metricsKpiGrid) metricsKpiGrid.style.display = 'none';
      if (perBandErrorSection) perBandErrorSection.style.display = 'none';
      return;
    }

    if (metricsUnavailNotice) metricsUnavailNotice.style.display = 'none';
    if (metricsKpiGrid) metricsKpiGrid.style.display = 'grid';

    if (kpiMae) kpiMae.textContent = metrics.mae ?? '--';
    if (kpiRmse) kpiRmse.textContent = metrics.rmse ?? '--';
    if (kpiPsnr) kpiPsnr.textContent = metrics.rgb_psnr !== undefined ? `${metrics.rgb_psnr} dB` : '-- dB';
    if (kpiSsim) kpiSsim.textContent = metrics.rgb_ssim ?? '--';

    if (perBandTableBody && metrics.per_band_mae) {
      if (perBandErrorSection) perBandErrorSection.style.display = 'block';
      perBandTableBody.innerHTML = '';
      const bandWls = {
        'B1': '443 nm', 'B2': '490 nm', 'B3': '560 nm', 'B4': '665 nm',
        'B5': '705 nm', 'B6': '740 nm', 'B7': '783 nm', 'B8': '842 nm',
        'B8A': '865 nm', 'B9': '945 nm', 'B10': '1375 nm', 'B11': '1610 nm', 'B12': '2190 nm'
      };

      const bandNames = {
        'B1': 'Coastal Aerosol', 'B2': 'Blue', 'B3': 'Green', 'B4': 'Red',
        'B5': 'Red Edge 1', 'B6': 'Red Edge 2', 'B7': 'Red Edge 3', 'B8': 'Broad NIR',
        'B8A': 'Narrow NIR', 'B9': 'Water Vapor', 'B10': 'Cirrus (Tropospheric)', 'B11': 'SWIR 1', 'B12': 'SWIR 2'
      };

      Object.keys(metrics.per_band_mae).forEach(bandKey => {
        const row = document.createElement('tr');
        const bMae = metrics.per_band_mae[bandKey];
        const bRmse = metrics.per_band_rmse ? metrics.per_band_rmse[bandKey] : '--';

        row.innerHTML = `
          <td><strong>${escapeHtml(bandKey)}</strong></td>
          <td>${escapeHtml(bandNames[bandKey] || 'Sentinel-2 Band')}</td>
          <td class="mono">${escapeHtml(bandWls[bandKey] || '--')}</td>
          <td class="mono" style="color: ${bandKey === 'B10' ? '#38bdf8' : 'var(--text-main)'}; font-weight: 600;">${escapeHtml(bMae)}</td>
          <td class="mono">${escapeHtml(bRmse)}</td>
        `;
        perBandTableBody.appendChild(row);
      });
    } else if (perBandErrorSection) {
      perBandErrorSection.style.display = 'none';
    }
  }


  // =========================================================================
  // 9. Initial Load on Page Mount
  // =========================================================================
  function syncHostingModeUI() {
    const isLive = Boolean(state.liveInferenceEnabled);

    if (publicDemoBanner) {
      publicDemoBanner.style.display = isLive ? 'none' : 'block';
    }
    if (heroModeBadge) {
      heroModeBadge.textContent = isLive
        ? '⚡ Local Live CPU Inference Enabled'
        : '🧪 Precomputed Demo Showcase (Run Locally for Live CPU Inference)';
    }
    if (sidebarExecMode) {
      sidebarExecMode.textContent = isLive
        ? 'Local CPU Inference | 15 Channels'
        : 'Public Demo Mode | 15 Channels';
    }
    if (btnQuickReconstructLabel) {
      btnQuickReconstructLabel.textContent = isLive
        ? 'Execute Cloud Removal'
        : 'Explore Benchmarks (Demo)';
    }
    if (btnRunInferenceLabel) {
      btnRunInferenceLabel.textContent = isLive
        ? 'Execute Cloud Removal Forward Pass'
        : 'Explore Precomputed Benchmarks (Live Disabled Online)';
    }
    if (btnInferenceRunLocal) {
      btnInferenceRunLocal.style.display = isLive ? 'none' : 'inline-flex';
    }

    if (btnSubmitUpload) {
      btnSubmitUpload.textContent = isLive
        ? 'Upload & Ingest Rasters'
        : 'Hosted Upload Disabled — Run GeoClear Locally';
    }

    if (ingestDemoNotice) {
      if (isLive) {
        ingestDemoNotice.style.display = 'none';
      } else {
        ingestDemoNotice.style.display = 'block';
        ingestDemoNotice.innerHTML = `
          <strong>Public Demonstration Mode:</strong> Hosted live reconstruction and server-side processing of uploaded imagery are disabled on this public tier.
          Use <button type="button" class="inline-link-btn" id="btn-notice-benchmarks">Benchmark Presets</button> to explore Munich &amp; Mumbai Dadar outputs, or view
          <button type="button" class="inline-link-btn" id="btn-notice-local">Run GeoClear Locally</button> to process your own Sentinel-1/2 imagery.
        `;
        document.getElementById('btn-notice-benchmarks')?.addEventListener('click', () => navigateTo('benchmarks'));
        document.getElementById('btn-notice-local')?.addEventListener('click', () => navigateTo('local-setup'));
      }
    }

    // Reflect exact checkpoint availability on Model Selection cards
    ['ecrformer', 'dsen2_cr'].forEach(mid => {
      const badge = document.getElementById(`badge-model-${mid}`);
      if (!badge) return;
      const modelLive = Boolean(isLive && state.liveModels[mid]);
      badge.textContent = modelLive ? 'Operational (Local)' : 'Precomputed Demo Only';
      badge.className = `model-badge ${modelLive ? '' : 'demo-badge'}`;
    });
  }

  async function initApp() {
    try {
      const res = await apiFetch('/api/status');
      const data = await res.json();

      state.liveInferenceEnabled = Boolean(data.live_inference_enabled);
      state.liveModels = data.live_models || {};

      syncHostingModeUI();

      // Support deep linking via URL hash (e.g., #local-setup or #benchmarks)
      const allowedViews = new Set(['home', 'input', 'models', 'inference', 'visuals', 'metrics', 'export', 'benchmarks', 'local-setup']);
      const hashView = window.location.hash.replace(/^#/, '').trim();
      if (allowedViews.has(hashView)) {
        navigateTo(hashView);
      }

      if (liveModeBanner) {
        liveModeBanner.style.display = 'block';
        if (state.liveInferenceEnabled) {
          const activeList = Object.entries(state.liveModels).filter(([, v]) => v).map(([k]) => k).join(', ');
          liveModeBanner.innerHTML = `
            <strong>Live CPU Inference Ready:</strong> Operational model checkpoints detected (${escapeHtml(activeList)}).
            Max patch size: <code>${data.max_infer_dim}x${data.max_infer_dim}</code> | Max upload: <code>${data.max_upload_mb} MB</code>.
          `;
        } else {
          liveModeBanner.innerHTML = `
            <strong>Public Demonstration Mode:</strong> Hosted live reconstruction is disabled on this public deployment tier.
            Explore genuine precomputed <strong>Munich</strong> and <strong>Mumbai Dadar</strong> results in
            <button type="button" class="inline-link-btn" id="btn-banner-benchmarks">Munich &amp; Mumbai</button>,
            <button type="button" class="inline-link-btn" id="btn-banner-visuals">Visual Results</button>, and
            <button type="button" class="inline-link-btn" id="btn-banner-metrics">Evaluation Metrics</button>,
            or <button type="button" class="inline-link-btn" id="btn-banner-local">Run GeoClear Locally</button>.
          `;
          document.getElementById('btn-banner-benchmarks')?.addEventListener('click', () => navigateTo('benchmarks'));
          document.getElementById('btn-banner-visuals')?.addEventListener('click', () => navigateTo('visuals'));
          document.getElementById('btn-banner-metrics')?.addEventListener('click', () => navigateTo('metrics'));
          document.getElementById('btn-banner-local')?.addEventListener('click', () => navigateTo('local-setup'));
        }
      }

      if (data.status === 'ready' && (data.has_opt || data.has_result)) {
        headerDatasetLabel.textContent = data.dataset_title;
        statusDot.className = 'status-indicator ready';
      } else {
        // Load genuine Mumbai Dadar precomputed demonstration silently without navigating away from Home
        await loadPrecomputedDemo('mumbai', 'ecrformer', false);
      }
    } catch (err) {
      console.warn('Backend not responding yet:', err);
    }
  }

  initApp();

});
