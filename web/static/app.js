(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // ── Application State ────────────────────────────────────────────────────
  const state = {
    imageId: null,
    filename: "",
    width: 0,
    height: 0,
    channels: 0,
    bitDepth: 8,
    sizeBytes: 0,
    previewUrl: "",
    svg: "",
    svgRev: 0,
    presets: {},
    defaultConfig: {},
    config: {},
    viewMode: "side", // side | split | original | vector
    backdrop: "checker", // checker | dark | light
    wireframe: false,
    pixelated: true,
    splitPct: 50,
    // Synchronized camera transform: screen = image * scale + (tx, ty)
    cam: { scale: 1, tx: 0, ty: 0 },
    abortCtrl: null,
    debounceTimer: null,
  };

  // ── DOM References ───────────────────────────────────────────────────────
  const dom = {
    fileInput: $("fileInput"),
    btnUpload: $("btnUpload"),
    btnEmptyUpload: $("btnEmptyUpload"),
    btnLoadDefaultSample: $("btnLoadDefaultSample"),
    sampleSelect: $("sampleSelect"),
    presetSelect: $("presetSelect"),
    autoRunToggle: $("autoRunToggle"),
    btnResetParams: $("btnResetParams"),
    btnTrace: $("btnTrace"),
    btnWireframe: $("btnWireframe"),
    btnPixelated: $("btnPixelated"),
    btnZoomOut: $("btnZoomOut"),
    btnZoomIn: $("btnZoomIn"),
    btnZoomReset: $("btnZoomReset"),
    btnFit: $("btnFit"),
    btnZoom4x: $("btnZoom4x"),
    btnCopySvg: $("btnCopySvg"),
    btnDownloadSvg: $("btnDownloadSvg"),
    btnToggleCode: $("btnToggleCode"),

    canvasHost: $("canvasHost"),
    emptyState: $("emptyState"),
    dropOverlay: $("dropOverlay"),
    loadingBadge: $("loadingBadge"),
    canvasHud: $("canvasHud"),
    hudCoord: $("hudCoord"),

    paneOriginal: $("paneOriginal"),
    paneDivider: $("paneDivider"),
    paneVector: $("paneVector"),
    paneSplit: $("paneSplit"),
    stageOriginal: $("stageOriginal"),
    stageVector: $("stageVector"),
    stageSplitOrig: $("stageSplitOrig"),
    stageSplitVec: $("stageSplitVec"),
    origImg: $("origImg"),
    splitOrigImg: $("splitOrigImg"),
    splitTopClip: $("splitTopClip"),
    splitHandle: $("splitHandle"),
    crosshairLeft: $("crosshairLeft"),
    crosshairRight: $("crosshairRight"),
    metaOrigInfo: $("metaOrigInfo"),
    metaVecInfo: $("metaVecInfo"),

    statStatus: $("statStatus"),
    statTime: $("statTime"),
    statResolved: $("statResolved"),
    statShapes: $("statShapes"),
    statAnchors: $("statAnchors"),
    statGradPrim: $("statGradPrim"),
    statSize: $("statSize"),

    qMean: $("qMean"),
    qP95: $("qP95"),
    qEdge: $("qEdge"),
    qHalf: $("qHalf"),
    qAlpha: $("qAlpha"),
    paletteCount: $("paletteCount"),
    paletteSwatches: $("paletteSwatches"),
    codeDrawer: $("codeDrawer"),
    svgCodeView: $("svgCodeView"),
    toast: $("toast"),
  };

  // ── Toast Helper ─────────────────────────────────────────────────────────
  let toastTimer = null;
  function showToast(msg, isError = false) {
    dom.toast.textContent = msg;
    dom.toast.classList.toggle("error", isError);
    dom.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => dom.toast.classList.add("hidden"), 2600);
  }

  function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  // ── Parameter Binding ────────────────────────────────────────────────────
  const SLIDER_KEYS = [
    "max_colors",
    "color_detail",
    "threshold",
    "path_fidelity",
    "corners",
    "noise_min_area",
    "max_stroke_width",
  ];
  const SELECT_KEYS = ["mode", "seam_strategy", "palette", "max_working_dim"];
  const INT_SELECT_KEYS = new Set(["max_working_dim"]);
  const BOOL_KEYS = [
    "detect_gradients",
    "detect_shapes",
    "snap_curves_to_lines",
    "analytic_polish",
    "refine_face_colors",
    "create_fills",
    "create_strokes",
    "preserve_alpha",
    "ignore_background",
    "auto_grouping",
    "compute_quality",
  ];

  function applyConfigToUi(cfg) {
    state.config = { ...cfg };

    for (const k of SELECT_KEYS) {
      const el = $(`cfg_${k}`);
      if (el && cfg[k] !== undefined) el.value = String(cfg[k]);
    }
    for (const k of SLIDER_KEYS) {
      const slider = $(`cfg_${k}`);
      const num = $(`num_${k}`);
      if (slider && cfg[k] !== undefined) slider.value = String(cfg[k]);
      if (num && cfg[k] !== undefined) num.value = String(cfg[k]);
    }
    for (const k of BOOL_KEYS) {
      const el = $(`cfg_${k}`);
      if (el && cfg[k] !== undefined) el.checked = Boolean(cfg[k]);
    }
    // Method segmented buttons
    document.querySelectorAll("#methodGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.method === cfg.method);
    });
    updateControlRelevance();
  }

  function readConfigFromUi() {
    const cfg = { ...state.config };
    for (const k of SELECT_KEYS) {
      const raw = $(`cfg_${k}`).value;
      cfg[k] = INT_SELECT_KEYS.has(k) ? Number(raw) : raw;
    }
    for (const k of SLIDER_KEYS) {
      cfg[k] = Number($(`cfg_${k}`).value);
    }
    for (const k of BOOL_KEYS) {
      cfg[k] = $(`cfg_${k}`).checked;
    }
    state.config = cfg;
    return cfg;
  }

  function updateControlRelevance() {
    const c = state.config;
    $("seamField").classList.toggle("dimmed", c.method !== "abutting");
    $("thresholdField").classList.toggle(
      "dimmed",
      c.mode !== "black_and_white" && c.mode !== "line_art"
    );
    $("strokeWidthField").classList.toggle(
      "dimmed",
      !c.create_strokes && c.mode !== "line_art"
    );
    $("maxColorsField").classList.toggle(
      "dimmed",
      c.palette !== "limited" && c.mode !== "grayscale"
    );
    $("colorDetailField").classList.toggle("dimmed", c.palette === "limited");
  }

  function onParamChanged(immediate = false) {
    readConfigFromUi();
    // Ensure at least one of fills/strokes remains enabled
    if (!state.config.create_fills && !state.config.create_strokes) {
      state.config.create_fills = true;
      $("cfg_create_fills").checked = true;
      showToast("至少需要开启「生成填充」或「中心线描边」之一");
    }
    updateControlRelevance();
    if (!state.imageId || !dom.autoRunToggle.checked) return;

    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => runVectorize(), immediate ? 10 : 140);
  }

  function bindParameterControls() {
    for (const k of SELECT_KEYS) {
      $(`cfg_${k}`).addEventListener("change", () => onParamChanged(true));
    }
    for (const k of BOOL_KEYS) {
      $(`cfg_${k}`).addEventListener("change", () => onParamChanged(true));
    }
    for (const k of SLIDER_KEYS) {
      const slider = $(`cfg_${k}`);
      const num = $(`num_${k}`);
      slider.addEventListener("input", () => {
        num.value = slider.value;
        onParamChanged(false);
      });
      num.addEventListener("change", () => {
        const min = Number(slider.min);
        const max = Number(slider.max);
        let v = Number(num.value);
        if (!Number.isFinite(v)) v = min;
        v = Math.max(min, Math.min(max, v));
        num.value = String(v);
        slider.value = String(v);
        onParamChanged(true);
      });
    }

    document.querySelectorAll("#methodGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.config.method = btn.dataset.method;
        document.querySelectorAll("#methodGroup .seg-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        onParamChanged(true);
      });
    });

    dom.presetSelect.addEventListener("change", () => {
      const p = state.presets[dom.presetSelect.value];
      if (!p) return;
      const keepQuality = $("cfg_compute_quality").checked;
      applyConfigToUi({ ...p.config, compute_quality: keepQuality });
      if (state.imageId && dom.autoRunToggle.checked) runVectorize();
    });

    dom.btnResetParams.addEventListener("click", () => {
      const preset = state.presets[dom.presetSelect.value];
      const base = preset ? preset.config : state.defaultConfig;
      applyConfigToUi({ ...base, compute_quality: $("cfg_compute_quality").checked });
      if (state.imageId) runVectorize();
    });

    dom.btnTrace.addEventListener("click", () => runVectorize());
  }

  // ── Synchronized Camera (Pan + Cursor-Anchored Zoom) ─────────────────────

  function activeReferencePane() {
    if (state.viewMode === "split") return dom.paneSplit;
    if (state.viewMode === "vector") return dom.paneVector;
    return dom.paneOriginal;
  }

  function applyCamera() {
    const { scale, tx, ty } = state.cam;
    const xform = `translate(${tx}px, ${ty}px) scale(${scale})`;
    const w = `${state.width}px`;
    const h = `${state.height}px`;

    for (const el of [dom.stageOriginal, dom.stageVector, dom.stageSplitOrig, dom.stageSplitVec]) {
      el.style.width = w;
      el.style.height = h;
      el.style.transform = xform;
    }

    dom.btnZoomReset.textContent = `${Math.round(scale * 100)}%`;

    // Auto-crisp pixelated rendering when zoomed in & toggle enabled
    const crisp = state.pixelated && scale >= 1.5;
    dom.origImg.classList.toggle("pixelated", crisp);
    dom.splitOrigImg.classList.toggle("pixelated", crisp);
  }

  function fitToViewport() {
    if (!state.width || !state.height) return;
    const pane = activeReferencePane();
    const rect = pane.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

    const pad = 44;
    const sx = (rect.width - pad * 2) / state.width;
    const sy = (rect.height - pad * 2) / state.height;
    const scale = Math.max(0.1, Math.min(8, Math.min(sx, sy)));
    state.cam.scale = scale;
    state.cam.tx = (rect.width - state.width * scale) * 0.5;
    state.cam.ty = (rect.height - state.height * scale) * 0.5;
    applyCamera();
  }

  function zoomToScale(targetScale, anchorPane = null, anchorX = null, anchorY = null) {
    if (!state.width || !state.height) return;
    const pane = anchorPane || activeReferencePane();
    const rect = pane.getBoundingClientRect();
    const mx = anchorX !== null ? anchorX : rect.width * 0.5;
    const my = anchorY !== null ? anchorY : rect.height * 0.5;

    const clamped = Math.max(0.1, Math.min(32.0, targetScale));
    const ratio = clamped / state.cam.scale;
    state.cam.tx = mx - (mx - state.cam.tx) * ratio;
    state.cam.ty = my - (my - state.cam.ty) * ratio;
    state.cam.scale = clamped;
    applyCamera();
  }

  function mountVectorSvg() {
    const target = state.viewMode === "split" ? dom.stageSplitVec : dom.stageVector;
    const other = state.viewMode === "split" ? dom.stageVector : dom.stageSplitVec;
    if (!state.svg) {
      target.innerHTML = "";
      other.innerHTML = "";
      return;
    }
    const rev = String(state.svgRev);
    const existing = target.firstElementChild || other.firstElementChild;
    if (existing && existing.dataset.svgRev === rev) {
      if (existing.parentElement !== target) {
        other.innerHTML = "";
        target.replaceChildren(existing);
      }
      return;
    }
    other.innerHTML = "";
    target.innerHTML = state.svg;
    if (target.firstElementChild) {
      target.firstElementChild.dataset.svgRev = rev;
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#viewModeGroup .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });

    dom.paneOriginal.classList.toggle("hidden", mode === "split" || mode === "vector");
    dom.paneDivider.classList.toggle("hidden", mode !== "side");
    dom.paneVector.classList.toggle("hidden", mode === "split" || mode === "original");
    dom.paneSplit.classList.toggle("hidden", mode !== "split");
    mountVectorSvg();
    dom.crosshairLeft.classList.add("hidden");
    dom.crosshairRight.classList.add("hidden");
    if (mode === "split") setSplitPct(state.splitPct);

    if (state.width) {
      requestAnimationFrame(() => fitToViewport());
    }
  }

  function setSplitPct(pct) {
    state.splitPct = Math.max(0, Math.min(100, pct));
    dom.splitHandle.style.left = `${state.splitPct}%`;
    dom.splitTopClip.style.clipPath = `inset(0 0 0 ${state.splitPct}%)`;
  }

  function bindViewportInteractions() {
    const panes = [dom.paneOriginal, dom.paneVector, dom.paneSplit];

    let panActive = false;
    let panPane = null;
    let panStartX = 0;
    let panStartY = 0;
    let panOrigTx = 0;
    let panOrigTy = 0;

    let splitDragging = false;

    dom.splitHandle.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      e.preventDefault();
      splitDragging = true;
      dom.splitHandle.setPointerCapture(e.pointerId);
    });

    dom.splitHandle.addEventListener("pointermove", (e) => {
      if (!splitDragging) return;
      const rect = dom.paneSplit.getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      setSplitPct(pct);
    });

    dom.splitHandle.addEventListener("pointerup", () => {
      splitDragging = false;
    });

    for (const pane of panes) {
      pane.addEventListener(
        "wheel",
        (e) => {
          if (!state.width) return;
          e.preventDefault();
          const rect = pane.getBoundingClientRect();
          const mx = e.clientX - rect.left;
          const my = e.clientY - rect.top;
          const factor = Math.exp(-e.deltaY * 0.0018);
          zoomToScale(state.cam.scale * factor, pane, mx, my);
        },
        { passive: false }
      );

      pane.addEventListener("pointerdown", (e) => {
        if (!state.width || splitDragging) return;
        if (e.button !== 0 && e.button !== 1) return;
        panActive = true;
        panPane = pane;
        panStartX = e.clientX;
        panStartY = e.clientY;
        panOrigTx = state.cam.tx;
        panOrigTy = state.cam.ty;
        pane.classList.add("dragging");
        pane.setPointerCapture(e.pointerId);
      });

      pane.addEventListener("pointermove", (e) => {
        if (!state.width) return;
        const rect = pane.getBoundingClientRect();
        const lx = e.clientX - rect.left;
        const ly = e.clientY - rect.top;

        if (panActive && panPane === pane) {
          state.cam.tx = panOrigTx + (e.clientX - panStartX);
          state.cam.ty = panOrigTy + (e.clientY - panStartY);
          applyCamera();
        }

        // Update synchronized pixel coordinate HUD + twin crosshairs in Side-by-Side mode
        const ix = (lx - state.cam.tx) / state.cam.scale;
        const iy = (ly - state.cam.ty) / state.cam.scale;
        if (ix >= 0 && ix <= state.width && iy >= 0 && iy <= state.height) {
          dom.hudCoord.textContent = `X: ${ix.toFixed(1)} , Y: ${iy.toFixed(1)} px`;
          if (state.viewMode === "side") {
            dom.crosshairLeft.style.left = `${lx}px`;
            dom.crosshairLeft.style.top = `${ly}px`;
            dom.crosshairRight.style.left = `${lx}px`;
            dom.crosshairRight.style.top = `${ly}px`;
            dom.crosshairLeft.classList.remove("hidden");
            dom.crosshairRight.classList.remove("hidden");
          }
        } else {
          dom.hudCoord.textContent = "X: — , Y: —";
          dom.crosshairLeft.classList.add("hidden");
          dom.crosshairRight.classList.add("hidden");
        }
      });

      pane.addEventListener("pointerup", () => {
        if (panActive && panPane === pane) {
          panActive = false;
          pane.classList.remove("dragging");
        }
      });

      pane.addEventListener("pointerleave", () => {
        dom.crosshairLeft.classList.add("hidden");
        dom.crosshairRight.classList.add("hidden");
      });

      pane.addEventListener("dblclick", () => {
        if (!state.width) return;
        if (Math.abs(state.cam.scale - 1.0) < 0.05) {
          fitToViewport();
        } else {
          zoomToScale(1.0);
        }
      });
    }

    // Toolbar view / backdrop / zoom buttons
    document.querySelectorAll("#viewModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.view));
    });

    document.querySelectorAll("#backdropGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.backdrop = btn.dataset.bg;
        document.querySelectorAll("#backdropGroup .seg-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        dom.canvasHost.classList.remove("bg-checker", "bg-dark", "bg-light");
        dom.canvasHost.classList.add(`bg-${state.backdrop}`);
      });
    });

    dom.btnWireframe.addEventListener("click", () => {
      state.wireframe = !state.wireframe;
      dom.btnWireframe.classList.toggle("active", state.wireframe);
      dom.stageVector.classList.toggle("wireframe", state.wireframe);
      dom.stageSplitVec.classList.toggle("wireframe", state.wireframe);
    });

    dom.btnPixelated.addEventListener("click", () => {
      state.pixelated = !state.pixelated;
      dom.btnPixelated.classList.toggle("active", state.pixelated);
      applyCamera();
    });

    dom.btnZoomOut.addEventListener("click", () => zoomToScale(state.cam.scale / 1.35));
    dom.btnZoomIn.addEventListener("click", () => zoomToScale(state.cam.scale * 1.35));
    dom.btnZoomReset.addEventListener("click", () => {
      if (Math.abs(state.cam.scale - 1.0) < 0.05) fitToViewport();
      else zoomToScale(1.0);
    });
    dom.btnFit.addEventListener("click", () => fitToViewport());
    dom.btnZoom4x.addEventListener("click", () => zoomToScale(4.0));

    window.addEventListener("resize", () => {
      if (state.width) applyCamera();
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") {
        return;
      }
      if (e.key === "1") setViewMode("side");
      else if (e.key === "2") setViewMode("split");
      else if (e.key === "3") setViewMode("original");
      else if (e.key === "4") setViewMode("vector");
      else if (e.key === "0") fitToViewport();
      else if (e.key === "+" || e.key === "=") zoomToScale(state.cam.scale * 1.3);
      else if (e.key === "-") zoomToScale(state.cam.scale / 1.3);
      else if (e.key.toLowerCase() === "o") dom.btnWireframe.click();
    });
  }

  // ── Image Upload, Drag-Drop, Paste & Sample Loading ──────────────────────

  function loadImageMeta(meta) {
    state.imageId = meta.image_id;
    state.filename = meta.filename;
    state.width = meta.width;
    state.height = meta.height;
    state.channels = meta.channels;
    state.bitDepth = meta.bit_depth;
    state.sizeBytes = meta.size_bytes;
    state.previewUrl = meta.preview_url;

    dom.origImg.src = meta.preview_url;
    dom.splitOrigImg.src = meta.preview_url;
    dom.metaOrigInfo.textContent = `${meta.width}×${meta.height} · ${meta.channels}ch ${meta.bit_depth}bit · ${formatBytes(meta.size_bytes)}`;
    dom.emptyState.classList.add("hidden");
    dom.canvasHud.classList.remove("hidden");
    dom.btnTrace.disabled = false;

    setSplitPct(state.splitPct);
    requestAnimationFrame(() => fitToViewport());
  }

  async function uploadFile(file) {
    if (!file) return;
    dom.loadingBadge.classList.remove("hidden");
    dom.statStatus.textContent = "上传图片中…";
    try {
      const buf = await file.arrayBuffer();
      const res = await fetch("/api/upload", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name || "upload.png"),
        },
        body: buf,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "上传失败");
      data.filename = decodeURIComponent(data.filename || file.name || "upload.png");
      loadImageMeta(data);
      await runVectorize();
    } catch (err) {
      showToast(err.message || "图片上传失败", true);
      dom.statStatus.textContent = "上传失败";
      dom.loadingBadge.classList.add("hidden");
    }
  }

  async function loadSampleById(sampleId) {
    if (!sampleId) return;
    dom.loadingBadge.classList.remove("hidden");
    dom.statStatus.textContent = "加载示例中…";
    try {
      const res = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "示例加载失败");
      loadImageMeta(data);
      if (data.recommended_preset && state.presets[data.recommended_preset]) {
        dom.presetSelect.value = data.recommended_preset;
        const keepQuality = $("cfg_compute_quality").checked;
        applyConfigToUi({ ...state.presets[data.recommended_preset].config, compute_quality: keepQuality });
      }
      await runVectorize();
    } catch (err) {
      showToast(err.message || "示例加载失败", true);
      dom.loadingBadge.classList.add("hidden");
    }
  }

  function bindUploadHandlers() {
    const openPicker = () => dom.fileInput.click();
    dom.btnUpload.addEventListener("click", openPicker);
    dom.btnEmptyUpload.addEventListener("click", openPicker);
    dom.btnLoadDefaultSample.addEventListener("click", () => {
      dom.sampleSelect.value = "geometric_logo";
      loadSampleById("geometric_logo");
    });

    dom.fileInput.addEventListener("change", () => {
      const file = dom.fileInput.files?.[0];
      dom.fileInput.value = "";
      if (file) uploadFile(file);
    });

    dom.sampleSelect.addEventListener("change", () => {
      if (dom.sampleSelect.value) loadSampleById(dom.sampleSelect.value);
    });

    // Global drag-and-drop onto canvas
    let dragCounter = 0;
    window.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragCounter++;
      dom.dropOverlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("dragleave", () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) dom.dropOverlay.classList.add("hidden");
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      dom.dropOverlay.classList.add("hidden");
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadFile(file);
    });

    // Clipboard paste (Ctrl+V)
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            uploadFile(file);
            showToast("已从剪贴板读取图片");
            break;
          }
        }
      }
    });
  }

  // ── Vectorization Request & Telemetry Update ─────────────────────────────

  function setQualityBadge(el, label, val, goodThresh, midThresh) {
    el.classList.remove("good", "mid", "warn");
    if (val === null || val === undefined) {
      el.textContent = `${label}: —`;
      return;
    }
    el.textContent = `${label}: ${val}`;
    const num = Number(val);
    if (Number.isFinite(num)) {
      if (num <= goodThresh) el.classList.add("good");
      else if (num <= midThresh) el.classList.add("mid");
      else el.classList.add("warn");
    }
  }

  async function runVectorize() {
    if (!state.imageId) return;
    if (state.abortCtrl) state.abortCtrl.abort();
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;

    const cfg = readConfigFromUi();
    dom.loadingBadge.classList.remove("hidden");
    dom.statStatus.textContent = "矢量化计算中…";

    try {
      const res = await fetch("/api/vectorize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: state.imageId, config: cfg }),
        signal: ctrl.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "矢量化失败");
      if (ctrl.signal.aborted) return;

      state.svg = data.svg;
      state.svgRev += 1;
      mountVectorSvg();
      dom.svgCodeView.textContent = data.svg;

      const s = data.stats;
      dom.metaVecInfo.textContent = `${s.resolved_method} · ${s.num_shapes} 形状 / ${s.num_anchors} 锚点 · ${data.elapsed_ms.toFixed(1)} ms`;
      dom.statStatus.textContent = "完成";
      dom.statTime.textContent = `${data.elapsed_ms.toFixed(1)} ms`;
      dom.statResolved.textContent = `${s.resolved_mode} / ${s.resolved_method}`;
      dom.statShapes.textContent = `${s.num_shapes} / ${s.num_strokes}`;
      dom.statAnchors.textContent = `${s.num_anchors}`;
      dom.statGradPrim.textContent = `${s.num_gradients} / ${s.num_primitives}`;
      dom.statSize.textContent = formatBytes(data.svg_bytes);

      // Quality metrics
      const q = data.quality;
      if (q && q.computed) {
        setQualityBadge(dom.qMean, "Mean ΔE", q.mean_delta_e.toFixed(3), 0.6, 2.0);
        setQualityBadge(dom.qP95, "P95 ΔE", q.p95_delta_e.toFixed(3), 1.5, 4.0);
        setQualityBadge(dom.qEdge, "Edge ΔE", q.edge_delta_e.toFixed(3), 3.0, 6.0);
        setQualityBadge(dom.qHalf, "Half ΔE", q.half_scale_mean_delta_e.toFixed(3), 0.8, 2.5);
        setQualityBadge(dom.qAlpha, "Alpha Err", q.max_alpha_error.toFixed(4), 0.01, 0.05);
      } else {
        setQualityBadge(dom.qMean, "Mean ΔE", null);
        setQualityBadge(dom.qP95, "P95 ΔE", null);
        setQualityBadge(dom.qEdge, "Edge ΔE", null);
        setQualityBadge(dom.qHalf, "Half ΔE", null);
        setQualityBadge(dom.qAlpha, "Alpha Err", null);
      }

      // Palette swatches
      dom.paletteCount.textContent = String(s.resolved_num_colors);
      dom.paletteSwatches.innerHTML = "";
      for (const hex of s.palette.slice(0, 48)) {
        const sw = document.createElement("button");
        sw.className = "swatch";
        sw.style.background = hex;
        sw.title = `${hex}（点击复制）`;
        sw.addEventListener("click", () => {
          navigator.clipboard?.writeText(hex);
          showToast(`已复制色值 ${hex}`);
        });
        dom.paletteSwatches.appendChild(sw);
      }

      dom.btnCopySvg.disabled = false;
      dom.btnDownloadSvg.disabled = false;
      applyCamera();
    } catch (err) {
      if (err.name === "AbortError") return;
      showToast(err.message || "矢量化出错", true);
      dom.statStatus.textContent = "错误";
    } finally {
      if (state.abortCtrl === ctrl) {
        dom.loadingBadge.classList.add("hidden");
      }
    }
  }

  // ── Export & Code Drawer ─────────────────────────────────────────────────

  function bindExportControls() {
    dom.btnCopySvg.addEventListener("click", async () => {
      if (!state.svg) return;
      try {
        await navigator.clipboard.writeText(state.svg);
        showToast("SVG 源码已复制到剪贴板");
      } catch {
        showToast("浏览器禁止剪贴板写入，请展开源码手动复制", true);
      }
    });

    dom.btnDownloadSvg.addEventListener("click", () => {
      if (!state.svg) return;
      const base = (state.filename || "vectorized").replace(/\.[^.]+$/, "");
      const blob = new Blob([state.svg], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${base}_${state.config.method.toLowerCase()}.svg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    dom.btnToggleCode.addEventListener("click", () => {
      dom.codeDrawer.classList.toggle("hidden");
      dom.btnToggleCode.classList.toggle("active", !dom.codeDrawer.classList.contains("hidden"));
      if (state.width) requestAnimationFrame(() => applyCamera());
    });
  }

  // ── Bootstrap ────────────────────────────────────────────────────────────

  async function init() {
    bindParameterControls();
    bindViewportInteractions();
    bindUploadHandlers();
    bindExportControls();

    try {
      const [presetRes, sampleRes] = await Promise.all([
        fetch("/api/presets").then((r) => r.json()),
        fetch("/api/samples").then((r) => r.json()),
      ]);

      state.defaultConfig = presetRes.default_config;
      dom.presetSelect.innerHTML = "";
      for (const p of presetRes.presets) {
        state.presets[p.id] = p;
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.id} — ${p.label}`;
        dom.presetSelect.appendChild(opt);
      }
      dom.presetSelect.value = "auto";
      applyConfigToUi({ ...state.defaultConfig, compute_quality: true });

      for (const s of sampleRes.samples) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.name}（${s.desc}）`;
        dom.sampleSelect.appendChild(opt);
      }
    } catch (err) {
      showToast(`初始化失败: ${err.message}`, true);
    }
  }

  init();
})();
