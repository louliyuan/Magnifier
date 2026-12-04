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

function initMethodStudio() {
  const studio = document.getElementById('methodStudio');
  const staticFig = document.getElementById('methodStaticFigure');
  if (!studio) return;

  const viewBtns = Array.from(document.querySelectorAll('[data-method-view]'));
  const playBtn = document.getElementById('msPlayBtn');
  const stagePills = Array.from(document.querySelectorAll('[data-ms-stage]'));
  const trainBtns = Array.from(document.querySelectorAll('[data-ms-train]'));
  const svgStages = Array.from(document.querySelectorAll('.ms-stage.ms-clickable'));
  const methodCards = Array.from(document.querySelectorAll('.method-card[data-method-card]'));

  const tileGrid1 = document.getElementById('msTileGrid1');
  const tileGrid2 = document.getElementById('msTileGrid2');
  const scan1 = document.getElementById('msScan1');
  const scan2 = document.getElementById('msScan2');
  const layerDotsWrap = document.getElementById('msLayerDots');
  const layerCaption = document.getElementById('msLayerCaption');
  const crossTitle = document.getElementById('msCrossTitle');
  const inspTag = document.getElementById('msInspTag');
  const inspText = document.getElementById('msInspText');

  const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const REGISTER_LAYERS = new Set([2, 6, 9, 14, 20]); // 0-indexed out of L=24 -> layers 3,7,10,15,21
  const TOTAL_LAYERS = 24;
  const TOUR_SEQUENCE = ['all', '1', '2', '3', '4', '5'];

  let currentView = 'interactive';
  let currentStage = 'all';
  let currentTrain = 'infer';
  let currentLayer = 0;
  let isPlaying = !prefersReducedMotion;
  let tourIndex = 0;
  let lastLayerTick = 0;
  let lastStageTick = 0;
  let lastScanTick = 0;

  // Tile scanner grids (7x5 on 14K, 8x6 on 20K)
  const GRID_SPECS = [
    { el: tileGrid1, scan: scan1, x: 202, y: 54, w: 120, h: 86, cols: 7, rows: 5, idx: 0, cx: 202, cy: 54 },
    { el: tileGrid2, scan: scan2, x: 202, y: 246, w: 120, h: 86, cols: 8, rows: 6, idx: 11, cx: 202, cy: 246 }
  ];

  function createSvgEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function buildTileGrids() {
    GRID_SPECS.forEach((spec) => {
      if (!spec.el) return;
      spec.el.innerHTML = '';
      const cw = spec.w / spec.cols;
      const ch = spec.h / spec.rows;
      for (let c = 1; c < spec.cols; c++) {
        const vx = (spec.x + c * cw).toFixed(2);
        spec.el.appendChild(createSvgEl('line', { x1: vx, y1: spec.y, x2: vx, y2: spec.y + spec.h }));
      }
      for (let r = 1; r < spec.rows; r++) {
        const hy = (spec.y + r * ch).toFixed(2);
        spec.el.appendChild(createSvgEl('line', { x1: spec.x, y1: hy, x2: spec.x + spec.w, y2: hy }));
      }
    });
  }

  const layerDotNodes = [];
  function buildLayerDots() {
    if (!layerDotsWrap) return;
    layerDotsWrap.innerHTML = '';
    layerDotNodes.length = 0;

    const startX = 594;
    const step = 10.5;
    const baseY = 401;

    for (let i = 0; i < TOTAL_LAYERS; i++) {
      const isReg = REGISTER_LAYERS.has(i);
      const g = createSvgEl('g', {
        class: `ms-layer-dot ${isReg ? 'is-reg' : 'is-global'}`,
        'data-layer-idx': i,
        tabindex: '0',
        role: 'button',
        'aria-label': `Layer ${i + 1}: ${isReg ? 'Register Attention (5R)' : 'Global Attention (19G)'}`
      });

      const h = isReg ? 17 : 12.5;
      const y = isReg ? baseY : baseY + 2.25;
      const rect = createSvgEl('rect', {
        x: (startX + i * step).toFixed(1),
        y: y.toFixed(1),
        width: '8.2',
        height: String(h),
        rx: '2.4',
        fill: isReg ? '#a855f7' : '#93c5fd',
        stroke: isReg ? '#6b21a8' : '#3b82f6',
        'stroke-width': '0.9'
      });

      const title = createSvgEl('title', {});
      title.textContent = `Layer ${String(i + 1).padStart(2, '0')}/24 · ${isReg ? 'Register Attn (5R)' : 'Global Attn (19G)'}`;
      g.appendChild(title);
      g.appendChild(rect);

      if (isReg || i === 0 || i === TOTAL_LAYERS - 1) {
        const lbl = createSvgEl('text', {
          x: (startX + i * step + 4.1).toFixed(1),
          y: '435',
          'text-anchor': 'middle',
          fill: isReg ? '#6b21a8' : '#64748b',
          'font-size': '7.2',
          'font-weight': isReg ? '800' : '600',
          'font-family': 'var(--font-mono)'
        });
        lbl.textContent = isReg ? `R` : String(i + 1);
        g.appendChild(lbl);
      }

      const activateLayer = (e) => {
        e.stopPropagation();
        pauseTour();
        setLayer(i);
        if (currentStage !== '4' && currentStage !== 'all') {
          setStage('4');
        }
      };
      g.addEventListener('click', activateLayer);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activateLayer(e);
        }
      });

      layerDotsWrap.appendChild(g);
      layerDotNodes.push({ g, rect, isReg });
    }
  }

  const INSPECTOR_COPY = {
    all: {
      infer: {
        tag: 'PIPELINE OVERVIEW',
        html: '<strong>Feed-Forward UHR 3D Reconstruction:</strong> Multi-view 14K/20K imagery splits into adaptive local tiles paired with downsampled global views, exchanging fine local detail and cross-view geometry through <strong>19 Global + 5 Register</strong> TWAA layers.'
      },
      stage1: {
        tag: 'STAGE 1 · ATTENTION LoRA',
        html: '<strong>Attention-Only Adaptation (Stage 1):</strong> Freezes DINOv3 &amp; DenseHead and injects low-rank LoRA adapters (<code>r = α = 8</code>) exclusively into attention projections under <code>L<sub>attn</sub> = 5L<sub>cam</sub> + 5L<sub>global</sub> + L<sub>tile</sub></code>.'
      },
      stage2: {
        tag: 'STAGE 2 · CAMERAHEAD FT',
        html: '<strong>Pose Refinement (Stage 2):</strong> Freezes the DINOv3 encoder, TWAA backbone, LoRA adapters, and DenseHead, fine-tuning only <code>CameraHead</code> with <code>L<sub>cam</sub></code> for accurate UHR multi-view pose calibration.'
      }
    },
    '1': {
      tag: 'STAGE 1 · UHR INPUTS',
      html: '<strong>Native Ultra-High-Resolution Inputs:</strong> Directly ingests multi-view imagery spanning heterogeneous resolutions (e.g., <code>14144×10560</code> 14K and <code>20544×14016</code> 20K) without destructive global downscaling.'
    },
    '2': {
      tag: 'STAGE 2 · ADAPTIVE TILING',
      html: '<strong>Tile-Wise Partitioning + Global Context:</strong> Each UHR image <code>I<sub>i</sub></code> splits into adaptive overlapping tiles (<code>7×5</code> / <code>8×6</code>) paired with a downsampled global view; a shared frozen <strong>DINOv3</strong> backbone encodes both streams.'
    },
    '3': {
      tag: 'STAGE 3 · SEQUENCE ASSEMBLY',
      html: '<strong>Multi-View Token Sequence:</strong> Per-view sequence prepends <strong>1 Camera Token</strong> + <strong>16 Scene/Register Tokens</strong> (<code>S<sub>i</sub> ∈ ℝ<sup>17×C</sup></code>) before local <em>Tile Tokens</em> and the <em>Global Token</em>.'
    },
    '4': {
      infer: {
        tag: 'STAGE 4 · 19G5R TWAA',
        html: '<strong>Tile-Wise Alternating Attention (L = 24):</strong> Runs per-view intra-tile attention, alternating cross-view between full <strong>Global Attention</strong> (19 layers) and compact <strong>Register Attention</strong> (5 layers at blocks <code>[3, 7, 10, 15, 21]</code> over <code>S<sub>1</sub>…S<sub>N</sub></code> only).'
      },
      stage1: {
        tag: 'STAGE 4 · LoRA TARGET',
        html: '<strong>LoRA-Adapted Attention Blocks:</strong> Low-rank adapters (<code>W = W<sub>0</sub> + (α/r)BA</code>, <code>r=α=8</code>) adapt multi-view attention without catastrophic forgetting of frozen dense depth priors.'
      },
      stage2: {
        tag: 'STAGE 4 · FROZEN BACKBONE',
        html: '<strong>Frozen 19G5R Features:</strong> During Stage 2, all 24 TWAA blocks and Stage-1 LoRA weights stay fixed, delivering consistent cross-view scene tokens to <code>CameraHead</code>.'
      }
    },
    '5': {
      infer: {
        tag: 'STAGE 5 · HEADS & 3D POINTS',
        html: '<strong>Geometry Decoding:</strong> <code>CameraHead</code> predicts multi-view extrinsics/intrinsics while frozen <code>DenseHead</code> decodes full-resolution depth maps, back-projecting into crisp, aligned <strong>3D Point Maps</strong> (drag preview box to orbit).'
      },
      stage1: {
        tag: 'STAGE 5 · FROZEN DENSEHEAD',
        html: '<strong>Preserved Dense Prior:</strong> Keeping <code>DenseHead</code> frozen in Stage 1 forces attention LoRA to align local tile geometry cleanly with global depth supervision.'
      },
      stage2: {
        tag: 'STAGE 5 · CAMERAHEAD FT',
        html: '<strong>Calibrated Extrinsics &amp; Intrinsics:</strong> Fine-tuning <code>CameraHead</code> alone sharpens relative oblique and nadir camera poses, removing multi-view ghosting in the merged 3D point cloud.'
      }
    }
  };

  function updateInspector() {
    if (!inspTag || !inspText) return;
    const entry = INSPECTOR_COPY[currentStage] || INSPECTOR_COPY.all;
    const payload = entry.tag ? entry : (entry[currentTrain] || entry.infer);
    inspTag.textContent = payload.tag;
    inspText.innerHTML = payload.html;
  }

  function syncCards() {
    methodCards.forEach((card) => {
      const stages = (card.dataset.methodCard || '').split(',');
      let active = false;
      if (currentStage !== 'all') {
        active = stages.includes(currentStage);
      } else if (currentTrain === 'stage1') {
        active = stages.includes('4');
      } else if (currentTrain === 'stage2') {
        active = stages.includes('5');
      }
      card.classList.toggle('is-highlighted', active);
    });
  }

  function setLayer(idx) {
    currentLayer = ((idx % TOTAL_LAYERS) + TOTAL_LAYERS) % TOTAL_LAYERS;
    const isReg = REGISTER_LAYERS.has(currentLayer);
    studio.dataset.attn = isReg ? 'register' : 'global';

    if (crossTitle) {
      crossTitle.textContent = isReg ? 'Register Attn (5R)' : 'Global Attn (19G)';
    }
    if (layerCaption) {
      const num = String(currentLayer + 1).padStart(2, '0');
      layerCaption.textContent = isReg
        ? `Layer ${num} / 24 · Register Attn (S₁ ↔ Sₙ Only)`
        : `Layer ${num} / 24 · Global Attention (All-View)`;
    }

    layerDotNodes.forEach(({ g, rect, isReg: nodeReg }, i) => {
      const isCur = i === currentLayer;
      g.classList.toggle('is-current', isCur);
      if (isCur) {
        rect.setAttribute('fill', nodeReg ? '#7c3aed' : '#2563eb');
      } else {
        rect.setAttribute('fill', nodeReg ? '#c084fc' : '#93c5fd');
      }
    });
  }

  const canvasWrap = document.getElementById('msCanvasWrap');
  const STAGE_SCROLL_CENTER = { all: 0, '1': 0, '2': 0.14, '3': 0.34, '4': 0.62, '5': 1.0 };

  function setStage(stage, autoPan = false) {
    currentStage = stage;
    studio.dataset.stage = stage;
    stagePills.forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.msStage === stage);
    });
    if (autoPan && canvasWrap && canvasWrap.scrollWidth > canvasWrap.clientWidth + 4) {
      const ratio = STAGE_SCROLL_CENTER[stage] ?? 0;
      const maxScroll = canvasWrap.scrollWidth - canvasWrap.clientWidth;
      canvasWrap.scrollTo({ left: Math.round(maxScroll * ratio), behavior: 'smooth' });
    }
    updateInspector();
    syncCards();
  }

  function setTrain(mode) {
    currentTrain = mode;
    studio.dataset.train = mode;
    trainBtns.forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.msTrain === mode);
    });
    updateInspector();
    syncCards();
  }

  function updatePlayBtnUI() {
    if (!playBtn) return;
    playBtn.classList.toggle('is-active', isPlaying);
    playBtn.setAttribute('aria-pressed', String(isPlaying));
    playBtn.innerHTML = isPlaying
      ? '<i class="fas fa-pause"></i><span>Pause Tour</span>'
      : '<i class="fas fa-play"></i><span>Play Tour</span>';
  }

  function pauseTour() {
    if (!isPlaying) return;
    isPlaying = false;
    updatePlayBtnUI();
  }

  function startTour() {
    isPlaying = true;
    tourIndex = Math.max(0, TOUR_SEQUENCE.indexOf(currentStage));
    const now = performance.now();
    lastLayerTick = now;
    lastStageTick = now;
    updatePlayBtnUI();
  }

  // Event Wiring
  viewBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.methodView;
      if (!target || target === currentView) return;
      currentView = target;
      viewBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      const showInteractive = target === 'interactive';
      studio.classList.toggle('is-hidden', !showInteractive);
      if (staticFig) staticFig.classList.toggle('is-hidden', showInteractive);
      if (!showInteractive) pauseTour();
    });
  });

  if (playBtn) {
    playBtn.addEventListener('click', () => {
      if (isPlaying) {
        pauseTour();
      } else {
        startTour();
      }
    });
  }

  stagePills.forEach((btn) => {
    btn.addEventListener('click', () => {
      pauseTour();
      setStage(btn.dataset.msStage || 'all', true);
    });
  });

  svgStages.forEach((group) => {
    group.addEventListener('click', () => {
      const id = group.dataset.stageId;
      if (!id) return;
      pauseTour();
      setStage(currentStage === id ? 'all' : id, true);
    });
  });

  trainBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      pauseTour();
      setTrain(btn.dataset.msTrain || 'infer');
    });
  });

  methodCards.forEach((card) => {
    card.addEventListener('click', () => {
      pauseTour();
      const ids = (card.dataset.methodCard || '').split(',');
      const targetStage = ids[0] === '1' ? '2' : (ids[0] || 'all');
      if (ids[0] === '5') {
        setStage('5', true);
      } else {
        setStage(targetStage, true);
      }
    });
  });

  // Live Interactive 3D Aerial Point Map Renderer (#method3dCanvas)
  const canvasBox = document.getElementById('ms3dBox');
  const canvas = document.getElementById('method3dCanvas');
  const points3D = [];
  let yaw = 0.62;
  let pitch = 0.64;
  let isDragging = false;
  let dragX = 0;
  let dragY = 0;

  function buildProceduralCityCloud() {
    points3D.length = 0;
    const n = 42;
    for (let iy = 0; iy < n; iy++) {
      for (let ix = 0; ix < n; ix++) {
        const u = (ix / (n - 1)) * 2 - 1;
        const v = (iy / (n - 1)) * 2 - 1;
        const blockX = Math.floor((u + 1.1) * 3.1);
        const blockY = Math.floor((v + 1.1) * 3.1);
        const fx = ((u + 1.1) * 3.1) - blockX;
        const fy = ((v + 1.1) * 3.1) - blockY;
        const isStreet = fx < 0.17 || fy < 0.17;
        const hill = 0.28 * Math.exp(-((u - 0.35) ** 2 + (v + 0.35) ** 2) * 3.2);
        const roofH = isStreet ? 0 : 0.14 + 0.11 * Math.sin(blockX * 1.9 + blockY * 2.7);
        const z = hill + roofH - 0.1;

        let r = 82, g = 92, b = 108;
        if (!isStreet && hill < 0.14) {
          const warm = ((blockX + blockY) % 2 === 0);
          r = warm ? 186 : 152;
          g = warm ? 96 : 108;
          b = warm ? 62 : 98;
        } else if (hill >= 0.14) {
          r = 56; g = 112; b = 62;
        }
        points3D.push({ x: u, y: v * 0.78, z, r, g, b });
      }
    }
  }

  function loadImageDataFromAssets() {
    const rgbImg = new Image();
    const depImg = new Image();
    let loaded = 0;
    let failed = false;

    const tryBuildFromPixels = () => {
      loaded += 1;
      if (loaded < 2 || failed) return;
      try {
        const w = 52;
        const h = 40;
        const c1 = document.createElement('canvas');
        const c2 = document.createElement('canvas');
        c1.width = c2.width = w;
        c1.height = c2.height = h;
        const x1 = c1.getContext('2d');
        const x2 = c2.getContext('2d');
        x1.drawImage(rgbImg, 0, 0, w, h);
        x2.drawImage(depImg, 0, 0, w, h);
        const dRgb = x1.getImageData(0, 0, w, h).data;
        const dDep = x2.getImageData(0, 0, w, h).data;

        const nextPts = [];
        for (let py = 0; py < h; py++) {
          for (let px = 0; px < w; px++) {
            const idx = (py * w + px) * 4;
            const rr = dRgb[idx];
            const gg = dRgb[idx + 1];
            const bb = dRgb[idx + 2];
            const mag = (0.36 * dDep[idx] + 0.50 * dDep[idx + 1] + 0.14 * dDep[idx + 2]) / 255;
            nextPts.push({
              x: (px / (w - 1)) * 2 - 1,
              y: ((py / (h - 1)) * 2 - 1) * 0.76,
              z: (mag - 0.42) * 0.75,
              r: rr,
              g: gg,
              b: bb
            });
          }
        }
        if (nextPts.length > 500) {
          points3D.length = 0;
          points3D.push(...nextPts);
        }
      } catch (_err) {
        // Fallback to procedural cloud cleanly on file:// origins
      }
    };

    rgbImg.onload = tryBuildFromPixels;
    depImg.onload = tryBuildFromPixels;
    rgbImg.onerror = depImg.onerror = () => { failed = true; };
    rgbImg.src = 'assets/depth/14k_disp_rgb.jpg';
    depImg.src = 'assets/depth/14k_disp_ours.jpg';
  }

  function renderPointCloud3D() {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(200, Math.round((rect.width || 220) * dpr));
    const targetH = Math.max(160, Math.round((rect.height || 176) * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const fov = Math.min(W, H) * 0.96;
    const camDist = 2.65;

    function project(px, py, pz) {
      const rx = px * cy - py * sy;
      const ry = px * sy + py * cy;
      const rz = py * sp + pz * cp; // tilted pitch around X
      const ty = ry * cp - pz * sp;
      const depth = camDist - ty;
      if (depth <= 0.2) return null;
      const scale = fov / depth;
      return {
        sx: W * 0.5 + rx * scale,
        sy: H * 0.54 - rz * scale,
        depth,
        scale
      };
    }

    // Subtle ground reference grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = Math.max(1, dpr * 0.7);
    for (let g = -1; g <= 1; g += 0.5) {
      const a = project(g, -0.8, -0.28);
      const b = project(g, 0.8, -0.28);
      if (a && b) {
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      }
      const c = project(-1, g * 0.8, -0.28);
      const d = project(1, g * 0.8, -0.28);
      if (c && d) {
        ctx.beginPath(); ctx.moveTo(c.sx, c.sy); ctx.lineTo(d.sx, d.sy); ctx.stroke();
      }
    }

    // Back-to-front depth sort for point map
    const projected = [];
    for (let i = 0; i < points3D.length; i++) {
      const p = points3D[i];
      const rx = p.x * cy - p.y * sy;
      const ry = p.x * sy + p.y * cy;
      const ty = ry * cp - p.z * sp;
      const tz = ry * sp + p.z * cp;
      const depth = camDist - ty;
      if (depth <= 0.3) continue;
      const s = fov / depth;
      projected.push({
        sx: W * 0.5 + rx * s,
        sy: H * 0.56 - tz * s,
        depth,
        size: Math.max(1.4 * dpr, (s / fov) * 3.1 * dpr),
        color: `rgb(${p.r},${p.g},${p.b})`
      });
    }
    projected.sort((a, b) => b.depth - a.depth);

    for (let i = 0; i < projected.length; i++) {
      const pt = projected[i];
      ctx.fillStyle = pt.color;
      ctx.fillRect(pt.sx - pt.size * 0.5, pt.sy - pt.size * 0.5, pt.size, pt.size);
    }

    // Hovering Camera Frustums above cloud
    const frustums = [
      { ox: -0.58, oy: -0.35, oz: 0.72, color: '#a855f7' },
      { ox: 0.55, oy: 0.25, oz: 0.78, color: '#f97316' }
    ];
    frustums.forEach((f) => {
      const tip = project(f.ox, f.oy, f.oz);
      const c1 = project(f.ox - 0.14, f.oy - 0.1, f.oz - 0.22);
      const c2 = project(f.ox + 0.14, f.oy - 0.1, f.oz - 0.22);
      const c3 = project(f.ox + 0.14, f.oy + 0.1, f.oz - 0.22);
      const c4 = project(f.ox - 0.14, f.oy + 0.1, f.oz - 0.22);
      if (!tip || !c1 || !c2 || !c3 || !c4) return;
      ctx.strokeStyle = f.color;
      ctx.lineWidth = Math.max(1.2, dpr);
      ctx.beginPath();
      [c1, c2, c3, c4].forEach((c) => {
        ctx.moveTo(tip.sx, tip.sy);
        ctx.lineTo(c.sx, c.sy);
      });
      ctx.moveTo(c1.sx, c1.sy);
      ctx.lineTo(c2.sx, c2.sy);
      ctx.lineTo(c3.sx, c3.sy);
      ctx.lineTo(c4.sx, c4.sy);
      ctx.closePath();
      ctx.stroke();
    });
  }

  if (canvasBox) {
    canvasBox.addEventListener('pointerdown', (e) => {
      isDragging = true;
      dragX = e.clientX;
      dragY = e.clientY;
      canvasBox.setPointerCapture(e.pointerId);
    });
    canvasBox.addEventListener('pointermove', (e) => {
      if (!isDragging) return;
      const dx = e.clientX - dragX;
      const dy = e.clientY - dragY;
      dragX = e.clientX;
      dragY = e.clientY;
      yaw += dx * 0.012;
      pitch = Math.max(0.22, Math.min(1.28, pitch + dy * 0.01));
    });
    canvasBox.addEventListener('pointerup', (e) => {
      isDragging = false;
      try { canvasBox.releasePointerCapture(e.pointerId); } catch (_err) {}
    });
    canvasBox.addEventListener('pointercancel', () => { isDragging = false; });
  }

  // Main requestAnimationFrame loop (tile scan, 24-layer stepper, tour, 3D turntable)
  function tick(now) {
    if (currentView === 'interactive') {
      if (!prefersReducedMotion) {
        if (now - lastScanTick > 360) {
          lastScanTick = now;
          GRID_SPECS.forEach((spec) => {
            spec.idx = (spec.idx + 1) % (spec.cols * spec.rows);
          });
        }
        GRID_SPECS.forEach((spec) => {
          if (!spec.scan) return;
          const cw = spec.w / spec.cols;
          const ch = spec.h / spec.rows;
          const tx = spec.x + (spec.idx % spec.cols) * cw;
          const ty = spec.y + Math.floor(spec.idx / spec.cols) * ch;
          spec.cx += (tx - spec.cx) * 0.24;
          spec.cy += (ty - spec.cy) * 0.24;
          spec.scan.setAttribute('x', spec.cx.toFixed(2));
          spec.scan.setAttribute('y', spec.cy.toFixed(2));
        });
      }

      if (isPlaying) {
        if (now - lastLayerTick > 850) {
          lastLayerTick = now;
          setLayer(currentLayer + 1);
        }
        if (now - lastStageTick > 4000) {
          lastStageTick = now;
          tourIndex = (tourIndex + 1) % TOUR_SEQUENCE.length;
          setStage(TOUR_SEQUENCE[tourIndex]);
        }
        if (!isDragging) {
          yaw += 0.0085;
        }
      } else if (!prefersReducedMotion && !isDragging) {
        yaw += 0.003;
      }

      renderPointCloud3D();
    }
    requestAnimationFrame(tick);
  }

  // Initialize
  buildTileGrids();
  buildLayerDots();
  buildProceduralCityCloud();
  loadImageDataFromAssets();
  setLayer(0);
  setStage('all');
  setTrain('infer');
  updatePlayBtnUI();
  renderPointCloud3D();

  const initNow = performance.now();
  lastLayerTick = initNow;
  lastStageTick = initNow;
  lastScanTick = initNow;
  requestAnimationFrame(tick);
}

document.addEventListener('DOMContentLoaded', () => {
  initDepthLoupe();
  initWipeSlider();
  initExtras();
  initMethodStudio();
});
