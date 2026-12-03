const METHOD_META = {
  rgb: { label: 'Input RGB', badge: 'Native UHR' },
  ours: { label: 'Magnifier (Ours)', badge: 'Tile-Wise + Global', isOurs: true },
  vggt_omega: { label: 'VGGT-Ω', badge: 'Baseline' },
  da3: { label: 'Depth Anything 3', badge: 'Giant (1B)' },
  pi3: { label: 'π³', badge: 'Baseline' },
  vggt: { label: 'VGGT', badge: 'Baseline' },
  urgt: { label: 'URGT', badge: 'Single-Image Patch' },
};

const DEPTH_SCENES = {
  '14k': {
    title: 'Austria 14K (14,144 × 10,560)',
    rois: [
      { name: 'Tower Crane & Courtyard', u: 0.474, v: 0.197 },
      { name: 'Stepped Urban Blocks', u: 0.233, v: 0.206 },
      { name: 'Central Canopy & Roads', u: 0.56, v: 0.52 },
    ],
  },
  '20k': {
    title: 'Austria 20K (20,544 × 14,016)',
    rois: [
      { name: 'Rotunda Dome & Courtyard', u: 0.355, v: 0.429 },
      { name: 'Old-Town Gables & Alleyways', u: 0.214, v: 0.722 },
      { name: 'Tree Canopies & Avenue', u: 0.360, v: 0.172 },
    ],
  },
};

/* =====================================================================
   1. Synchronized Magnifier Depth Loupe
   ===================================================================== */
function initDepthLoupe() {
  const grid = document.getElementById('loupeGrid');
  const roiGroup = document.getElementById('loupeRoiGroup');
  const zoomSlider = document.getElementById('loupeZoomSlider');
  const zoomLabel = document.getElementById('loupeZoomLabel');
  const slot3Select = document.getElementById('loupeSlot3');
  const slot4Select = document.getElementById('loupeSlot4');
  const sceneButtons = Array.from(document.querySelectorAll('[data-loupe-scene]'));
  if (!grid || !zoomSlider) return;

  let activeScene = '14k';
  let zoom = Number(zoomSlider.value) || 2.8;
  let pointerPos = { u: 0.474, v: 0.197 };
  let isHovering = false;
  let pinnedRoi = false;

  const slots = ['rgb', 'ours', slot3Select.value, slot4Select.value];
  const cards = [];

  function buildCards() {
    grid.innerHTML = '';
    cards.length = 0;
    slots.forEach((method, idx) => {
      const meta = METHOD_META[method] || { label: method, badge: '' };
      const card = document.createElement('div');
      card.className = 'loupe-card' + (meta.isOurs ? ' is-ours' : '');

      const stage = document.createElement('div');
      stage.className = 'loupe-stage';

      const img = document.createElement('img');
      img.className = 'loupe-img';
      img.alt = meta.label;
      img.decoding = 'async';

      const reticle = document.createElement('div');
      reticle.className = 'loupe-reticle';

      const lens = document.createElement('div');
      lens.className = 'loupe-lens';

      stage.append(img, reticle, lens);

      const caption = document.createElement('div');
      caption.className = 'loupe-caption';
      const titleSpan = document.createElement('span');
      titleSpan.textContent = meta.label;
      const badgeSpan = document.createElement('span');
      badgeSpan.className = 'loupe-badge';
      badgeSpan.textContent = meta.badge;
      caption.append(titleSpan, badgeSpan);

      card.append(stage, caption);
      grid.appendChild(card);

      const state = { idx, card, stage, img, reticle, lens, titleSpan, badgeSpan, method };
      cards.push(state);

      stage.addEventListener('mouseenter', (e) => {
        pinnedRoi = false;
        isHovering = true;
        updatePosFromEvent(e, stage);
        renderLenses();
      });
      stage.addEventListener('mousemove', (e) => {
        pinnedRoi = false;
        isHovering = true;
        updatePosFromEvent(e, stage);
        renderLenses();
      });
      stage.addEventListener('mouseleave', () => {
        isHovering = false;
        if (!pinnedRoi) hideLenses();
      });
      stage.addEventListener('click', (e) => {
        updatePosFromEvent(e, stage);
        pinnedRoi = !pinnedRoi;
        isHovering = true;
        clearActiveRois();
        renderLenses();
      });
      stage.addEventListener('touchstart', (e) => {
        if (e.touches.length) {
          pinnedRoi = false;
          isHovering = true;
          updatePosFromEvent(e.touches[0], stage);
          renderLenses();
        }
      }, { passive: true });
      stage.addEventListener('touchmove', (e) => {
        if (e.touches.length) {
          e.preventDefault();
          updatePosFromEvent(e.touches[0], stage);
          renderLenses();
        }
      }, { passive: false });
      stage.addEventListener('touchend', () => {
        isHovering = false;
        if (!pinnedRoi) hideLenses();
      });
    });
  }

  function updatePosFromEvent(pt, stage) {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointerPos.u = Math.max(0, Math.min(1, (pt.clientX - rect.left) / rect.width));
    pointerPos.v = Math.max(0, Math.min(1, (pt.clientY - rect.top) / rect.height));
  }

  function syncSlotSources() {
    cards.forEach((c, idx) => {
      const m = slots[idx];
      c.method = m;
      const meta = METHOD_META[m] || { label: m, badge: '' };
      c.card.className = 'loupe-card' + (meta.isOurs ? ' is-ours' : '');
      c.titleSpan.textContent = meta.label;
      c.badgeSpan.textContent = meta.badge;
      const dispSrc = `assets/depth/${activeScene}_disp_${m}.jpg?v=20261202l1`;
      const hdSrc = `assets/depth/${activeScene}_hd_${m}.jpg?v=20261202l1`;
      if (c.img.getAttribute('src') !== dispSrc) {
        c.img.src = dispSrc;
      }
      c.lens.style.backgroundImage = `url('${hdSrc}')`;
    });
  }

  function clearActiveRois() {
    roiGroup.querySelectorAll('.roi-chip').forEach((b) => b.classList.remove('is-active'));
  }

  function renderRois() {
    roiGroup.innerHTML = '';
    const rois = DEPTH_SCENES[activeScene].rois;
    rois.forEach((roi, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'roi-chip' + (i === 0 && pinnedRoi ? ' is-active' : '');
      btn.textContent = roi.name;
      btn.addEventListener('click', () => {
        pointerPos = { u: roi.u, v: roi.v };
        pinnedRoi = true;
        isHovering = true;
        clearActiveRois();
        btn.classList.add('is-active');
        renderLenses();
      });
      roiGroup.appendChild(btn);
    });
  }

  function hideLenses() {
    cards.forEach((c) => {
      c.lens.classList.remove('is-visible');
      c.reticle.classList.remove('is-visible');
    });
  }

  function renderLenses() {
    if (!isHovering && !pinnedRoi) {
      hideLenses();
      return;
    }
    cards.forEach((c) => {
      const rect = c.img.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const lw = c.lens.offsetWidth || 190;
      const lh = c.lens.offsetHeight || 140;
      const px = pointerPos.u * rect.width;
      const py = pointerPos.v * rect.height;

      c.reticle.style.left = `${px}px`;
      c.reticle.style.top = `${py}px`;
      c.reticle.classList.add('is-visible');

      const clampedX = Math.max(lw / 2, Math.min(rect.width - lw / 2, px));
      const clampedY = Math.max(lh / 2, Math.min(rect.height - lh / 2, py));
      c.lens.style.left = `${clampedX - lw / 2}px`;
      c.lens.style.top = `${clampedY - lh / 2}px`;

      const bgW = rect.width * zoom;
      const bgH = rect.height * zoom;
      c.lens.style.backgroundSize = `${bgW}px ${bgH}px`;
      const bgX = Math.max(0, Math.min(bgW - lw, px * zoom - lw / 2));
      const bgY = Math.max(0, Math.min(bgH - lh, py * zoom - lh / 2));
      c.lens.style.backgroundPosition = `-${bgX}px -${bgY}px`;
      c.lens.classList.add('is-visible');
    });
  }

  zoomSlider.addEventListener('input', () => {
    zoom = Number(zoomSlider.value) || 2.8;
    zoomLabel.textContent = `${zoom.toFixed(1)}×`;
    renderLenses();
  });

  slot3Select.addEventListener('change', () => {
    slots[2] = slot3Select.value;
    syncSlotSources();
    renderLenses();
  });
  slot4Select.addEventListener('change', () => {
    slots[3] = slot4Select.value;
    syncSlotSources();
    renderLenses();
  });

  sceneButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      activeScene = btn.dataset.loupeScene;
      sceneButtons.forEach((b) => b.classList.toggle('is-active', b === btn));
      const firstRoi = DEPTH_SCENES[activeScene].rois[0];
      pointerPos = { u: firstRoi.u, v: firstRoi.v };
      pinnedRoi = true;
      syncSlotSources();
      renderRois();
      requestAnimationFrame(renderLenses);
    });
  });

  window.addEventListener('resize', renderLenses);
  buildCards();
  // Pre-pin first iconic ROI so visitors immediately see the magnifying lens effect on load
  pinnedRoi = true;
  syncSlotSources();
  renderRois();
  cards[0].img.addEventListener('load', () => requestAnimationFrame(renderLenses), { once: true });
}

/* =====================================================================
   2. Vanilla Multi-Lane Interactive Wipe Slider (4 synchronized lanes)
   ===================================================================== */
const WIPE_PRESETS = {
  '14k_disp': { caption: 'Austria 14K · Full Frame (14,144 × 10,560)', prefix: '14k_disp' },
  '20k_disp': { caption: 'Austria 20K · Full Frame (20,544 × 14,016)', prefix: '20k_disp' },
};

function initWipeSlider() {
  const stage = document.getElementById('wipeStage');
  const captionEl = document.getElementById('wipeCaption');
  const baseSelect = document.getElementById('wipeBaselineSelect');
  const tabBtns = Array.from(document.querySelectorAll('[data-wipe-preset]'));
  if (!stage || !baseSelect) return;

  let preset = '14k_disp';
  let baselineMethod = baseSelect.value; // e.g., vggt_omega
  let splits = [0.22, 0.56, 0.78]; // dividers between [Input, Ours, Baseline-A, DA3]
  let draggingIdx = -1;

  const layers = [
    { key: 'rgb', name: 'Input RGB', isOurs: false },
    { key: 'ours', name: 'Magnifier (Ours)', isOurs: true },
    { key: 'base', name: METHOD_META[baselineMethod].label, isOurs: false },
    { key: 'da3', name: 'DA3-Giant', isOurs: false },
  ];

  const layerEls = [];
  const labelEls = [];
  const handleEls = [];

  function build() {
    stage.innerHTML = '';
    layerEls.length = 0;
    labelEls.length = 0;
    handleEls.length = 0;

    layers.forEach((l, i) => {
      const div = document.createElement('div');
      div.className = 'wipe-layer';
      div.style.zIndex = String(i + 1);
      const img = document.createElement('img');
      img.alt = l.name;
      img.decoding = 'async';
      div.appendChild(img);
      stage.appendChild(div);
      layerEls.push({ div, img, meta: l });

      const lbl = document.createElement('div');
      lbl.className = 'wipe-label' + (l.isOurs ? ' is-ours' : '');
      lbl.textContent = l.name;
      stage.appendChild(lbl);
      labelEls.push(lbl);
    });

    for (let i = 0; i < 3; i++) {
      const h = document.createElement('div');
      h.className = 'wipe-handle';
      const knob = document.createElement('div');
      knob.className = 'wipe-knob';
      knob.innerHTML = '<i class="fas fa-arrows-alt-h"></i>';
      h.appendChild(knob);
      h.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        draggingIdx = i;
        h.setPointerCapture(e.pointerId);
      });
      stage.appendChild(h);
      handleEls.push(h);
    }

    stage.addEventListener('pointermove', (e) => {
      if (draggingIdx < 0) return;
      const rect = stage.getBoundingClientRect();
      const x = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
      const minGap = 0.06;
      const lo = draggingIdx === 0 ? 0.04 : splits[draggingIdx - 1] + minGap;
      const hi = draggingIdx === splits.length - 1 ? 0.96 : splits[draggingIdx + 1] - minGap;
      splits[draggingIdx] = Math.max(lo, Math.min(hi, x));
      layout();
    });
    const endDrag = () => { draggingIdx = -1; };
    window.addEventListener('pointerup', endDrag);
    window.addEventListener('pointercancel', endDrag);
  }

  function updateImages() {
    const info = WIPE_PRESETS[preset];
    captionEl.textContent = info.caption;
    const keys = ['rgb', 'ours', baselineMethod, 'da3'];
    const names = ['Input RGB', 'Magnifier (Ours)', METHOD_META[baselineMethod].label, 'DA3-Giant'];
    layerEls.forEach((el, i) => {
      el.img.src = `assets/depth/${info.prefix}_${keys[i]}.jpg?v=20261202l1`;
      labelEls[i].textContent = names[i];
    });
  }

  function layout() {
    const bounds = [0, ...splits, 1];
    layerEls.forEach((el, i) => {
      const leftPct = (bounds[i] * 100).toFixed(3);
      const rightPct = ((1 - bounds[i + 1]) * 100).toFixed(3);
      if (i > 0) {
        el.div.style.clipPath = `inset(0 ${rightPct}% 0 ${leftPct}%)`;
      }
      const midPct = ((bounds[i] + bounds[i + 1]) * 50).toFixed(2);
      labelEls[i].style.left = `${midPct}%`;
      labelEls[i].style.opacity = (bounds[i + 1] - bounds[i]) > 0.07 ? '1' : '0';
    });
    handleEls.forEach((h, i) => {
      h.style.left = `${(splits[i] * 100).toFixed(3)}%`;
    });
  }

  tabBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      preset = btn.dataset.wipePreset;
      tabBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      updateImages();
    });
  });

  baseSelect.addEventListener('change', () => {
    baselineMethod = baseSelect.value;
    updateImages();
  });

  const resetBtn = document.getElementById('wipeResetBtn');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      splits = [0.22, 0.56, 0.78];
      layout();
    });
  }

  build();
  updateImages();
  layout();
}

/* =====================================================================
   3. Paper Table Tabs + Collapsible Grids + Copy BibTeX
   ===================================================================== */
function initExtras() {

  // Table tabs
  const tableBtns = Array.from(document.querySelectorAll('[data-table-tab]'));
  const tablePanels = Array.from(document.querySelectorAll('[data-table-panel]'));
  tableBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.tableTab;
      tableBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      tablePanels.forEach((p) => p.classList.toggle('is-hidden', p.dataset.tablePanel !== id));
    });
  });

  // Copy BibTeX
  const copyBtn = document.getElementById('copyBibBtn');
  const bibCode = document.getElementById('bibtexCode');
  if (copyBtn && bibCode) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(bibCode.innerText).then(() => {
        copyBtn.innerHTML = '<i class="fas fa-check"></i> Copied';
        setTimeout(() => {
          copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
        }, 1800);
      });
    });
  }
}

/* 4. Method Overview */
function initMethodOverview() {
  const diagram = document.getElementById('method-architecture');
  if (!diagram) return;

  const spotlight = diagram.querySelector('.method-spotlight');
  const status = document.getElementById('method-step');
  const button = document.getElementById('method-replay');
  const toolbar = button.closest('.method-playback');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  // Insets are measured against the original architecture.png, not the viewport.
  const steps = [
    ['Ultra-high-resolution inputs', '4% 79.7% 10% 0.5%'],
    ['Adaptive tiling and DINOv3 encoding', '2.3% 50.1% 10% 22.9%'],
    ['TWAA: 19 Global + 5 Register layers', '0.5% 31.6% 3% 52.1%'],
    ['Camera poses and depth maps', '10.5% 1.1% 56.4% 68.6%'],
    ['Reconstructed 3D point maps', '43.5% 0.8% 2.5% 70.6%'],
  ];
  let timer;
  let hasPlayed = false;

  function showFullDiagram() {
    clearTimeout(timer);
    spotlight.hidden = true;
    status.textContent = 'Full architecture';
    button.textContent = 'Replay animation';
  }

  function showStep(index) {
    if (index === steps.length) {
      showFullDiagram();
      return;
    }
    const [label, inset] = steps[index];
    status.textContent = `${index + 1} / ${steps.length} · ${label}`;
    spotlight.style.inset = inset;
    spotlight.hidden = false;
    timer = setTimeout(() => showStep(index + 1), 1450);
  }

  function play() {
    if (reducedMotion.matches) return;
    hasPlayed = true;
    observer?.disconnect();
    button.textContent = 'Show full diagram';
    showStep(0);
  }

  const observer = 'IntersectionObserver' in window
    ? new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting && entry.intersectionRatio >= 0.55) && !hasPlayed) play();
    }, { threshold: 0.55 })
    : null;

  function applyMotionPreference() {
    showFullDiagram();
    toolbar.hidden = reducedMotion.matches;
    observer?.disconnect();
    if (!reducedMotion.matches && !hasPlayed) observer?.observe(diagram);
  }

  button.addEventListener('click', () => {
    if (spotlight.hidden) play();
    else showFullDiagram();
  });
  reducedMotion.addEventListener('change', applyMotionPreference);
  applyMotionPreference();
}

document.addEventListener('DOMContentLoaded', () => {
  initMethodOverview();
  initDepthLoupe();
  initWipeSlider();
  initExtras();
});
