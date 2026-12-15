const RING_CIRCUMFERENCE = 188.5;

const state = {
  activePage: "liveViewPage",
  activeRegTab: "liveCamTab",
  uploadFilesData: [],
  targetPersonId: null,
  targetPersonName: null,
  deleteTarget: null,
  galleryPerson: null,
  autoCaptureActive: false,
  autoPollTimer: null,
  previewPollTimer: null,
  regZoom: 1.0,
  regAutoFollow: false,
  showRegZoneOnLive: true,
  regUseFullFrame: false,
  registerZone: null,
  zoneDraft: null,
  zoneDragState: null,
  autoThumbCount: 0,
  people: [],
  events: [],
  lastTopEventId: null,
  unreadAlerts: 0,
  soundEnabled: localStorage.getItem("sentinel_sound") === "1",
  videoFitMode: localStorage.getItem("sentinel_video_fit") === "contain" ? "contain" : "cover",
  telegramEnabled: true,
  telegramTogglePending: false,
  theme: localStorage.getItem("sentinel_theme") || "dark",
  sidebarCollapsed: localStorage.getItem("sentinel_sidebar_collapsed") === "1",
  lastBeepAt: 0,
  audioCtx: null,
  lastStatus: null,
  manualTrackId: null,
};

const el = (id) => document.getElementById(id);

function maskRtspUrl(url) {
  if (!url) return "—";
  if (/^\d+$/.test(url.trim())) return `Webcam (${url.trim()})`;
  return url.replace(/(rtsp:\/\/[^:/?#]+:)([^@]+)(@)/i, "$1****$3");
}

function showToast(message, type = "info") {
  const container = el("toastContainer");
  const div = document.createElement("div");
  div.className = `toast ${type}`;
  div.textContent = message;
  container.appendChild(div);
  setTimeout(() => div.remove(), 4200);
}

function playAlertBeep() {
  if (!state.soundEnabled) return;
  const now = Date.now();
  if (now - state.lastBeepAt < 4000) return;
  state.lastBeepAt = now;

  try {
    if (!state.audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioCtx();
    }
    const ctx = state.audioCtx;
    if (ctx.state === "suspended") ctx.resume();

    [880, 660].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      const start = ctx.currentTime + idx * 0.14;
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.exponentialRampToValueAtTime(0.15, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.12);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.13);
    });
  } catch {
    // Ignore browser autoplay restrictions
  }
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

/* Theme & Sound & Clock */
function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("sentinel_theme", theme);
  el("themeIconSun").classList.toggle("hidden", theme === "light");
  el("themeIconMoon").classList.toggle("hidden", theme === "dark");
}

function applyVideoFitMode(mode) {
  const fitContain = mode === "contain";
  state.videoFitMode = fitContain ? "contain" : "cover";
  localStorage.setItem("sentinel_video_fit", state.videoFitMode);
  const stage = el("videoStage");
  if (stage) {
    stage.classList.toggle("fit-contain", fitContain);
  }
  const btn = el("videoFitToggleBtn");
  if (btn) {
    btn.textContent = fitContain ? "Fit" : "Fill";
    btn.classList.toggle("is-fit", fitContain);
    btn.title = fitContain ? "Fit mode (click for Fill)" : "Fill mode (click for Fit)";
  }
}

function syncTelegramToggleUi(enabled) {
  const isOn = Boolean(enabled);
  state.telegramEnabled = isOn;

  const topBtn = el("topbarTelegramBtn");
  const topLabel = el("topbarTelegramLabel");
  if (topBtn && topLabel) {
    topBtn.classList.toggle("tg-on", isOn);
    topBtn.classList.toggle("tg-paused", !isOn);
    topLabel.textContent = isOn ? "Telegram: ON" : "Telegram: PAUSED";
  }

  const banner = el("telegramPausedBanner");
  if (banner) {
    banner.classList.toggle("hidden", isOn);
  }

  const settingsToggle = el("telegramToggle");
  if (settingsToggle && settingsToggle.checked !== isOn) {
    settingsToggle.checked = isOn;
  }
}

async function setTelegramEnabled(nextEnabled) {
  const target = Boolean(nextEnabled);
  if (!target) {
    const ok = window.confirm("Phone alerts will stop. Continue?");
    if (!ok) {
      syncTelegramToggleUi(true);
      return false;
    }
  }

  state.telegramTogglePending = true;
  try {
    const res = await apiJson("/api/telegram/enabled", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: target }),
    });
    const finalEnabled = Boolean(res.enabled);
    syncTelegramToggleUi(finalEnabled);
    if (finalEnabled) {
      showToast("Telegram alerts resumed", "success");
    } else {
      showToast("Telegram alerts paused. Phone alerts stopped.", "info");
    }
    pollStatusAndEvents();
    return true;
  } catch (err) {
    syncTelegramToggleUi(!target);
    showToast(err.message, "error");
    return false;
  } finally {
    state.telegramTogglePending = false;
  }
}

async function loadTelegramEnabledState() {
  try {
    const res = await apiJson("/api/telegram/enabled");
    if (typeof res.enabled === "boolean") {
      syncTelegramToggleUi(res.enabled);
    }
  } catch {
    // Wait for status poll fallback
  }
}

function syncSoundUi() {
  localStorage.setItem("sentinel_sound", state.soundEnabled ? "1" : "0");
  el("soundToggleBtn").classList.toggle("sound-active", state.soundEnabled);
  el("soundIconOn").classList.toggle("hidden", !state.soundEnabled);
  el("soundIconOff").classList.toggle("hidden", state.soundEnabled);
  el("soundBtnLabel").textContent = state.soundEnabled ? "Sound On" : "Sound Off";
  el("settingsSoundToggle").checked = state.soundEnabled;
}

function updateClock() {
  const now = new Date();
  const timeStr = now.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const dateStr = now.toLocaleDateString([], { weekday: "short", day: "2-digit", month: "short", year: "numeric" });
  el("liveClock").textContent = `${timeStr} • ${dateStr}`;
  const res = state.lastStatus?.resolution && state.lastStatus.resolution !== "—" ? ` • ${state.lastStatus.resolution}` : "";
  el("videoTimestampChip").textContent = `${timeStr}${res}`;
}

/* Navigation & Sidebar */
function switchPage(pageId) {
  state.activePage = pageId;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === pageId);
  });
  document.querySelectorAll(".page").forEach((page) => {
    page.classList.toggle("active", page.id === pageId);
  });
  if (pageId === "alertsPage") {
    state.unreadAlerts = 0;
    updateAlertsBadge();
  }
  closeMobileDrawer();
}

function updateAlertsBadge() {
  const badge = el("navAlertsBadge");
  if (state.unreadAlerts > 0) {
    badge.textContent = String(state.unreadAlerts);
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }
}

function closeMobileDrawer() {
  el("appLayout").classList.remove("drawer-open");
  el("drawerBackdrop").classList.add("hidden");
}

/* Register Authorized Person Modal & Auto Capture */
function getPoseInstruction(count, active) {
  if (count >= 30) return "Registered successfully, 30 photos saved";
  if (!active && count === 0) return "Slowly turn left, right, up, down during capture";
  if (count >= 24) return "Look down a little";
  if (count >= 18) return "Look up a little";
  if (count >= 12) return "Turn slightly right";
  if (count >= 6) return "Turn slightly left";
  return "Look straight at the camera";
}

function setProgress(active, label = "Checking photo quality...") {
  el("registerProgress").classList.toggle("hidden", !active);
  el("registerProgressText").textContent = label;
}

function setRingProgress(count, target = 30, done = false) {
  const ratio = Math.max(0, Math.min(1, count / Math.max(1, target)));
  const offset = RING_CIRCUMFERENCE * (1 - ratio);
  const circle = el("ringProgressCircle");
  circle.style.strokeDashoffset = String(offset);
  circle.classList.toggle("ring-done", done || count >= target);
  el("autoProgressCount").textContent = `${count}/${target}`;
}

function updateRegisterButtonState() {
  const nameVal = el("personNameInput").value.trim();
  const hasIdentity = Boolean(state.targetPersonId || nameVal);
  const hasCaptureArea = Boolean(state.registerZone || state.regUseFullFrame);
  el("captureLiveBtn").disabled = !hasIdentity || state.autoCaptureActive || !hasCaptureArea;

  const uploadCount = state.uploadFilesData.length;
  el("uploadRegisterBtn").disabled = !hasIdentity || uploadCount < 3 || uploadCount > 10;
}

function syncRegZoneBadgeUi() {
  const badge = el("regZoneBadge");
  const overlay = el("modalNoZoneOverlay");
  const cornerBtn = el("editRegZoneCornerBtn");
  const needsZone = !state.registerZone && !state.regUseFullFrame;

  if (overlay) {
    overlay.classList.toggle("hidden", !needsZone);
  }
  if (cornerBtn) {
    cornerBtn.classList.toggle("hidden", needsZone);
  }
  if (el("regFullCamToggle")) {
    el("regFullCamToggle").checked = Boolean(state.regUseFullFrame);
  }
  if (badge) {
    if (state.registerZone && !state.regUseFullFrame) {
      badge.textContent = "Zone ready";
      badge.className = "reg-zone-badge badge-ready";
    } else if (state.regUseFullFrame) {
      badge.textContent = "Full camera active";
      badge.className = "reg-zone-badge badge-ready";
    } else {
      badge.textContent = "No zone set";
      badge.className = "reg-zone-badge badge-missing";
    }
  }
  updateRegisterButtonState();
}

async function loadRegisterZone() {
  try {
    const res = await apiJson("/api/register/zone");
    state.registerZone = res.register_zone || null;
  } catch {
    // Ignore transient failure
  }
  syncRegZoneBadgeUi();
  return state.registerZone;
}

function switchRegTab(tabId) {
  state.activeRegTab = tabId;
  document.querySelectorAll(".reg-tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.regTab === tabId);
  });
  document.querySelectorAll(".reg-tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === tabId);
  });
  el("captureLiveBtn").classList.toggle("hidden", tabId !== "liveCamTab");
  el("uploadRegisterBtn").classList.toggle("hidden", tabId !== "uploadPhotosTab");
  if (!el("registerModal").classList.contains("hidden")) {
    if (tabId === "liveCamTab") {
      startModalPreviewStream();
      startPreviewStatusPoll();
    } else {
      stopModalPreviewStream();
    }
  }
  updateRegisterButtonState();
}

function getPreviewStreamUrl() {
  const followVal = state.regAutoFollow ? "1" : "0";
  const fullVal = state.regUseFullFrame ? "1" : "0";
  return `/api/register/preview?zoom=${encodeURIComponent(state.regZoom.toFixed(1))}&follow=${followVal}&full_view=${fullVal}&m=${Date.now()}`;
}

function startModalPreviewStream() {
  if (state.activeRegTab !== "liveCamTab") return;
  el("modalLivePreview").src = getPreviewStreamUrl();
}

function stopModalPreviewStream() {
  el("modalLivePreview").src = "";
  if (state.previewPollTimer) {
    clearInterval(state.previewPollTimer);
    state.previewPollTimer = null;
  }
}

async function pushPreviewConfig(extra = {}) {
  const isModalOpen = !el("registerModal").classList.contains("hidden");
  try {
    await apiJson("/api/register/preview-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        zoom: state.regZoom,
        auto_follow: state.regAutoFollow,
        modal_open: isModalOpen,
        show_zone: state.showRegZoneOnLive,
        use_full_frame: state.regUseFullFrame,
        ...extra,
      }),
    });
  } catch {
    // Fallback gracefully
  }
}

function syncPreviewControlsUi() {
  el("regZoomSlider").value = String(state.regZoom.toFixed(1));
  el("regZoomVal").textContent = `${state.regZoom.toFixed(1)}x`;
  document.querySelectorAll(".reg-follow-btn").forEach((btn) => {
    const isFollow = btn.dataset.follow === "1";
    btn.classList.toggle("active", isFollow === state.regAutoFollow);
  });
  if (el("showRegZoneToggle")) {
    el("showRegZoneToggle").checked = Boolean(state.showRegZoneOnLive);
  }
  syncRegZoneBadgeUi();
}

function renderZoneEditorBox() {
  const box = el("zoneSelectionBox");
  const coords = el("zoneCoordsText");
  const saveBtn = el("saveRegZoneBtn");
  const z = state.zoneDraft;
  if (!z) {
    box.classList.add("hidden");
    coords.textContent = "No zone selected — drag a rectangle on the image";
    saveBtn.disabled = true;
    return;
  }
  box.classList.remove("hidden");
  box.style.left = `${(z.x1 * 100).toFixed(3)}%`;
  box.style.top = `${(z.y1 * 100).toFixed(3)}%`;
  box.style.width = `${((z.x2 - z.x1) * 100).toFixed(3)}%`;
  box.style.height = `${((z.y2 - z.y1) * 100).toFixed(3)}%`;
  coords.textContent = `x1=${z.x1.toFixed(3)}, y1=${z.y1.toFixed(3)}, x2=${z.x2.toFixed(3)}, y2=${z.y2.toFixed(3)}`;
  const validSize = (z.x2 - z.x1) >= 0.04 && (z.y2 - z.y1) >= 0.04;
  saveBtn.disabled = !validSize;
}

function openRegZoneModal() {
  state.zoneDragState = null;
  state.zoneDraft = state.registerZone ? { ...state.registerZone } : null;
  el("zoneSnapshotImg").src = `/api/register/preview?snapshot=1&full=1&t=${Date.now()}`;
  renderZoneEditorBox();
  el("regZoneModal").classList.remove("hidden");
}

function closeRegZoneModal() {
  state.zoneDragState = null;
  el("regZoneModal").classList.add("hidden");
}

function startPreviewStatusPoll() {
  if (state.previewPollTimer) clearInterval(state.previewPollTimer);
  const poll = async () => {
    if (el("registerModal").classList.contains("hidden") || state.activeRegTab !== "liveCamTab" || state.autoCaptureActive) {
      return;
    }
    try {
      const st = await apiJson("/api/register/status");
      if ("register_zone" in st) {
        state.registerZone = st.register_zone || null;
        syncRegZoneBadgeUi();
      }
      if ("stream_status" in st && state.lastStatus) {
        state.lastStatus.stream_status = st.stream_status;
        state.lastStatus.stream_error = st.stream_error;
        state.lastStatus.masked_source = st.masked_source;
      }
      syncModalCameraOverlay(st);
      const facePx = Number(st.face_size_px || 0);
      el("modalFaceSizeChip").textContent = facePx > 0 ? `Face: ${facePx} px` : "Face: -- px";
      const msgEl = el("autoStatusMessage");
      const hasArea = Boolean(state.registerZone || state.regUseFullFrame);
      const streamOffline = (st.stream_status || state.lastStatus?.stream_status) !== "connected";
      const previewMsg = streamOffline && (st.stream_error || state.lastStatus?.stream_error)
        ? (st.stream_error || state.lastStatus?.stream_error)
        : (st.preview_message || (hasArea ? "Stand in front of the camera" : "Set registration zone first"));
      msgEl.textContent = previewMsg;
      msgEl.className = "auto-status-msg";
      if (streamOffline || /set registration zone|move closer|blurry|only one|stand in front|look at|too small|unable to open|timeout|auth|missing/i.test(previewMsg)) {
        msgEl.classList.add(streamOffline ? "status-error" : "status-warn");
      }
    } catch {
      // Ignore transient errors
    }
  };
  poll();
  state.previewPollTimer = setInterval(poll, 450);
}

function syncModalCameraOverlay(stOverride = null) {
  const srcData = stOverride || state.lastStatus || {};
  const isConnected = srcData.stream_status === "connected";
  el("modalOfflinePlaceholder").classList.toggle("hidden", isConnected);
  const reasonEl = el("modalOfflineReason");
  if (reasonEl && !isConnected) {
    const errText = srcData.stream_error || `Unable to reach ${srcData.masked_source || maskRtspUrl(srcData.source)}`;
    reasonEl.textContent = errText;
  }
}

function clearUploadSelection() {
  state.uploadFilesData = [];
  el("multiPhotoUploadInput").value = "";
  el("uploadThumbsGrid").innerHTML = "";
  el("uploadSelectedArea").classList.add("hidden");
  el("uploadFeedbackText").classList.add("hidden");
  el("uploadFeedbackText").textContent = "";
  updateRegisterButtonState();
}

function resetAutoCaptureUi() {
  state.autoCaptureActive = false;
  state.autoThumbCount = 0;
  if (state.autoPollTimer) {
    clearInterval(state.autoPollTimer);
    state.autoPollTimer = null;
  }
  setRingProgress(0, 30, false);
  el("autoPoseInstruction").textContent = "Look straight, slightly left, slightly right, up, and down (30 samples)";
  const hasArea = Boolean(state.registerZone || state.regUseFullFrame);
  el("autoStatusMessage").textContent = hasArea ? "Stand in front of the camera" : "Set registration zone first";
  el("autoStatusMessage").className = hasArea ? "auto-status-msg" : "auto-status-msg status-warn";
  el("modalFaceSizeChip").textContent = "Face: -- px";
  el("autoThumbGrid").innerHTML = "";
  el("autoThumbGrid").classList.add("hidden");
}

async function openRegisterModal(personId = null, personName = null, autoStart = false) {
  state.targetPersonId = personId;
  state.targetPersonName = personName;
  if (state.lastStatus && "register_zone" in state.lastStatus) {
    state.registerZone = state.lastStatus.register_zone || null;
  }
  resetAutoCaptureUi();
  clearUploadSelection();
  setProgress(false);
  syncPreviewControlsUi();
  switchRegTab("liveCamTab");

  if (personId && personName) {
    el("registerModalTitle").textContent = "Register Authorized Person";
    el("registerModalSub").textContent = `Adding samples to ${personName}`;
    el("personNameInput").value = personName;
    el("personNameInput").disabled = true;
  } else {
    el("registerModalTitle").textContent = "Register Authorized Person";
    el("registerModalSub").textContent = "Capture 30 live face samples or upload 3-10 photos";
    el("personNameInput").value = "";
    el("personNameInput").disabled = false;
  }

  el("registerModal").classList.remove("hidden");
  await loadRegisterZone();
  pushPreviewConfig({ modal_open: true, show_zone: state.showRegZoneOnLive, use_full_frame: state.regUseFullFrame });
  startModalPreviewStream();
  startPreviewStatusPoll();
  syncModalCameraOverlay();
  updateRegisterButtonState();

  if (autoStart && (personName || el("personNameInput").value.trim())) {
    if (!state.registerZone && !state.regUseFullFrame) {
      showToast("Set registration zone first or check 'Use full camera view'.", "error");
    } else {
      startAutoCapture();
    }
  } else if (!personId) {
    setTimeout(() => el("personNameInput").focus(), 50);
  }
}

async function closeRegisterModal(cancelActive = true) {
  closeRegZoneModal();
  if (cancelActive && state.autoCaptureActive) {
    try {
      await apiJson("/api/register/cancel", { method: "POST" });
    } catch {
      // Ignore cancel errors on close
    }
    await loadPersons();
  }
  state.regUseFullFrame = false;
  if (el("regFullCamToggle")) el("regFullCamToggle").checked = false;
  stopModalPreviewStream();
  resetAutoCaptureUi();
  clearUploadSelection();
  setProgress(false);
  el("registerModal").classList.add("hidden");
  pushPreviewConfig({ modal_open: false, use_full_frame: false });
}

function renderAutoCaptureStatus(st) {
  const count = Number(st.count || 0);
  const target = Number(st.target || 30);
  const facePx = Number(st.face_size_px || 0);

  el("modalFaceSizeChip").textContent = facePx > 0 ? `Face: ${facePx} px` : "Face: -- px";
  setRingProgress(count, target, st.status === "done");
  el("autoPoseInstruction").textContent = getPoseInstruction(count, Boolean(st.active));

  const msgEl = el("autoStatusMessage");
  msgEl.textContent = st.message || "";
  msgEl.className = "auto-status-msg";
  if (st.status === "error") {
    msgEl.classList.add("status-error");
  } else if (st.status === "done") {
    msgEl.classList.add("status-done");
  } else if (/move closer|blurry|only one|no face|offline|waiting|stand in front|look at|too small/i.test(st.message || "")) {
    msgEl.classList.add("status-warn");
  }

  const thumbs = st.thumbnails || [];
  if (thumbs.length > 0) {
    el("autoThumbGrid").classList.remove("hidden");
  }
  if (thumbs.length > state.autoThumbCount) {
    const grid = el("autoThumbGrid");
    for (let i = state.autoThumbCount; i < thumbs.length; i += 1) {
      const img = document.createElement("img");
      img.src = thumbs[i];
      img.alt = `Sample ${i + 1}`;
      grid.appendChild(img);
    }
    state.autoThumbCount = thumbs.length;
    grid.scrollTop = grid.scrollHeight;
  }
}

async function pollAutoCaptureStatus() {
  try {
    const st = await apiJson("/api/register/status");
    renderAutoCaptureStatus(st);

    if (st.status === "done") {
      if (state.autoPollTimer) {
        clearInterval(state.autoPollTimer);
        state.autoPollTimer = null;
      }
      state.autoCaptureActive = false;
      showToast("Registered successfully, 30 photos saved", "success");
      await loadPersons();
      setTimeout(() => closeRegisterModal(false), 650);
    } else if (!st.active && (st.status === "error" || st.status === "cancelled")) {
      if (state.autoPollTimer) {
        clearInterval(state.autoPollTimer);
        state.autoPollTimer = null;
      }
      state.autoCaptureActive = false;
      if (!state.targetPersonId) {
        el("personNameInput").disabled = false;
      }
      updateRegisterButtonState();
      if (st.status === "error") {
        showToast(st.message || "Auto-capture stopped.", "error");
      }
      await loadPersons();
    }
  } catch {
    // Keep polling briefly on transient network hiccup
  }
}

async function startAutoCapture() {
  const name = el("personNameInput").value.trim();
  if (!name) {
    showToast("Please enter a person name first.", "error");
    el("personNameInput").focus();
    return;
  }
  if (!state.registerZone && !state.regUseFullFrame) {
    showToast("Set registration zone first or check 'Use full camera view'.", "error");
    return;
  }

  resetAutoCaptureUi();
  state.autoCaptureActive = true;
  el("personNameInput").disabled = true;
  updateRegisterButtonState();

  try {
    const st = await apiJson("/api/register/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, use_full_frame: state.regUseFullFrame }),
    });
    renderAutoCaptureStatus(st);
    state.autoPollTimer = setInterval(pollAutoCaptureStatus, 300);
  } catch (err) {
    state.autoCaptureActive = false;
    if (!state.targetPersonId) el("personNameInput").disabled = false;
    updateRegisterButtonState();
    showToast(err.message, "error");
  }
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function handleMultiPhotoSelect(event) {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (files.length === 0) return;

  const fb = el("uploadFeedbackText");
  if (files.length < 3 || files.length > 10) {
    clearUploadSelection();
    fb.textContent = `Selected ${files.length} photo(s). Please choose between 3 and 10 photos.`;
    fb.className = "auto-status-msg status-error";
    fb.classList.remove("hidden");
    return;
  }

  try {
    const dataUrls = await Promise.all(files.map(readFileAsDataUrl));
    state.uploadFilesData = dataUrls;
    el("uploadSelectedCount").textContent = `${dataUrls.length} photos selected`;
    el("uploadSelectedArea").classList.remove("hidden");
    fb.classList.add("hidden");

    const grid = el("uploadThumbsGrid");
    grid.innerHTML = "";
    dataUrls.forEach((src, i) => {
      const img = document.createElement("img");
      img.src = src;
      img.alt = `Selected ${i + 1}`;
      grid.appendChild(img);
    });
    updateRegisterButtonState();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function submitBatchUpload() {
  const name = el("personNameInput").value.trim();
  if (!name || state.uploadFilesData.length < 3 || state.uploadFilesData.length > 10) return;

  const fb = el("uploadFeedbackText");
  fb.classList.add("hidden");
  el("uploadRegisterBtn").disabled = true;
  setProgress(true, "Validating faces & registering photos...");

  try {
    const res = await apiJson("/api/register/upload-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, images: state.uploadFilesData }),
    });
    showToast(`Registered successfully, ${res.saved_count} photos saved`, "success");
    await loadPersons();
    await closeRegisterModal(false);
  } catch (err) {
    fb.textContent = err.message;
    fb.className = "auto-status-msg status-error";
    fb.classList.remove("hidden");
    showToast(err.message, "error");
    updateRegisterButtonState();
  } finally {
    setProgress(false);
  }
}

/* People Page & Gallery Modal */
function openDeletePersonModal(person) {
  state.deleteTarget = { type: "person", person };
  el("confirmDeleteTitle").textContent = "Remove Registered Person";
  el("confirmDeleteText").textContent = `Delete "${person.name}" and all ${person.sample_count} saved photo(s)?`;
  el("confirmDeleteModal").classList.remove("hidden");
}

function openDeletePhotoModal(personKey, filename) {
  state.deleteTarget = { type: "photo", personKey, filename };
  el("confirmDeleteTitle").textContent = "Delete Saved Photo";
  el("confirmDeleteText").textContent = `Delete "${filename}" and remove its face embedding?`;
  el("confirmDeleteModal").classList.remove("hidden");
}

function closeDeleteModal() {
  state.deleteTarget = null;
  el("confirmDeleteModal").classList.add("hidden");
}

async function openGalleryModal(person) {
  state.galleryPerson = person;
  el("galleryModalTitle").textContent = person.name;
  el("galleryModalSub").textContent = "Loading saved photos...";
  el("galleryGrid").innerHTML = `<div class="empty-state">Loading photos...</div>`;
  el("galleryModal").classList.remove("hidden");
  await refreshGalleryModal();
}

function closeGalleryModal() {
  state.galleryPerson = null;
  el("galleryModal").classList.add("hidden");
}

async function refreshGalleryModal() {
  if (!state.galleryPerson) return;
  const key = state.galleryPerson.safe_name || state.galleryPerson.name;
  try {
    const data = await apiJson(`/api/people/${encodeURIComponent(key)}/photos`);
    const photos = data.photos || [];
    el("galleryModalTitle").textContent = data.name;
    el("galleryModalSub").textContent = `${photos.length} sample${photos.length === 1 ? "" : "s"}`;
    const grid = el("galleryGrid");
    if (photos.length === 0) {
      grid.innerHTML = `<div class="empty-state">No photos left for this person. Click "Add more photos" to capture new samples.</div>`;
      return;
    }

    grid.innerHTML = "";
    photos.forEach((ph) => {
      const card = document.createElement("div");
      card.className = "gallery-item";

      const img = document.createElement("img");
      img.src = ph.url;
      img.alt = ph.filename;
      img.title = ph.added_at ? `Captured ${ph.added_at}` : ph.filename;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger-outline";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => openDeletePhotoModal(data.safe_name || data.name, ph.filename));

      card.appendChild(img);
      card.appendChild(delBtn);
      grid.appendChild(card);
    });
  } catch (err) {
    el("galleryGrid").innerHTML = `<div class="empty-state">${err.message}</div>`;
  }
}

function renderPeopleGrid() {
  const query = el("searchPeopleInput").value.trim().toLowerCase();
  const filtered = state.people.filter((p) => p.name.toLowerCase().includes(query));
  el("navPeopleBadge").textContent = String(state.people.length);

  const grid = el("peopleGrid");
  if (filtered.length === 0) {
    grid.innerHTML = `<div class="empty-state">${
      state.people.length === 0
        ? "No registered people yet. Click \"Register person\" to authorize someone."
        : "No registered person matches your search."
    }</div>`;
    return;
  }

  grid.innerHTML = "";
  filtered.forEach((p) => {
    const card = document.createElement("div");
    card.className = "person-card";
    card.title = `Click to view ${p.name}'s saved photos`;
    card.addEventListener("click", () => openGalleryModal(p));

    const img = document.createElement("img");
    img.className = "person-avatar";
    img.src = p.thumbnail_url || "";
    img.alt = p.name;

    const info = document.createElement("div");
    info.className = "person-card-info";
    const nameEl = document.createElement("div");
    nameEl.className = "person-name";
    nameEl.textContent = p.name;
    const subEl = document.createElement("div");
    subEl.className = "person-samples";
    subEl.textContent = `${p.sample_count} sample${p.sample_count === 1 ? "" : "s"}`;
    info.appendChild(nameEl);
    info.appendChild(subEl);

    const strip = document.createElement("div");
    strip.className = "person-thumb-strip";
    (p.preview_thumbnails || []).slice(0, 5).forEach((tUrl, i) => {
      const tImg = document.createElement("img");
      tImg.src = tUrl;
      tImg.alt = `${p.name} sample ${i + 1}`;
      strip.appendChild(tImg);
    });

    const actions = document.createElement("div");
    actions.className = "person-card-actions";

    const angleBtn = document.createElement("button");
    angleBtn.type = "button";
    angleBtn.className = "btn btn-secondary";
    angleBtn.textContent = "Add more photos";
    angleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openRegisterModal(p.id, p.name, true);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-danger-outline";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openDeletePersonModal(p);
    });

    actions.appendChild(angleBtn);
    actions.appendChild(delBtn);

    card.appendChild(img);
    card.appendChild(info);
    if (strip.children.length > 0) {
      card.appendChild(strip);
    }
    card.appendChild(actions);
    grid.appendChild(card);
  });
}

async function loadPersons() {
  try {
    const data = await apiJson("/api/persons");
    state.people = data.persons || [];
    renderPeopleGrid();
  } catch (err) {
    showToast(err.message, "error");
  }
}

/* Alerts & Lightbox & CSV */
function openLightbox(ev) {
  const matchScore = Number(ev.face_score ?? 0).toFixed(2);
  const secondScore = Number(ev.second_score ?? 0).toFixed(2);
  el("lightboxImg").src = ev.frame_url || ev.crop_url || ev.thumbnail || "";
  el("lightboxTitle").textContent = ev.status === "unauthorized" ? "UNAUTHORIZED PERSON" : ev.label;
  el("lightboxMeta").textContent = `${ev.detail} • ${ev.timestamp} • Det ${ev.confidence} • Match ${matchScore} • 2nd ${secondScore}`;
  el("lightboxModal").classList.remove("hidden");
}

function closeLightbox() {
  el("lightboxModal").classList.add("hidden");
}

function renderAlertsTimeline(events) {
  const unauthOnly = (events || []).filter((ev) => ev && ev.status === "unauthorized");
  state.events = unauthOnly;
  const container = el("alertsTimeline");
  if (state.events.length === 0) {
    container.innerHTML = `<div class="empty-state">No unauthorized alert captures recorded yet.</div>`;
    return;
  }

  container.innerHTML = "";
  state.events.forEach((ev) => {
    const row = document.createElement("div");
    row.className = "timeline-item is-unauth";

    const img = document.createElement("img");
    img.className = "timeline-thumb";
    img.src = ev.crop_url || ev.thumbnail || "";
    img.alt = "Unauthorized Person";
    img.title = "Click to enlarge snapshot";
    img.addEventListener("click", () => openLightbox(ev));

    const info = document.createElement("div");
    info.className = "timeline-info";

    const top = document.createElement("div");
    top.className = "timeline-top";

    const badge = document.createElement("span");
    badge.className = "status-tag tag-unauth";
    badge.textContent = "UNAUTHORIZED";

    const title = document.createElement("span");
    title.className = "timeline-title";
    title.textContent = "Unauthorized Person";

    top.appendChild(badge);
    top.appendChild(title);

    const matchScore = Number(ev.face_score ?? 0).toFixed(2);
    const secondScore = Number(ev.second_score ?? 0).toFixed(2);
    const meta = document.createElement("div");
    meta.className = "timeline-meta";
    meta.textContent = `${ev.detail} • Person #${ev.track_id} • Det ${ev.confidence} • Match ${matchScore} • 2nd ${secondScore}`;

    info.appendChild(top);
    info.appendChild(meta);

    const timeEl = document.createElement("div");
    timeEl.className = "timeline-time mono";
    timeEl.textContent = ev.timestamp;

    row.appendChild(img);
    row.appendChild(info);
    row.appendChild(timeEl);
    container.appendChild(row);
  });
}

function exportAlertsCsv() {
  const unauthEvents = (state.events || []).filter((ev) => ev && ev.status === "unauthorized");
  if (!unauthEvents.length) {
    showToast("No unauthorized alerts to export.", "info");
    return;
  }
  const headers = ["id", "timestamp", "iso_time", "status", "label", "detail", "track_id", "confidence", "face_score", "second_score"];
  const escape = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = [headers.join(",")];
  unauthEvents.forEach((ev) => {
    rows.push(headers.map((h) => escape(ev[h])).join(","));
  });
  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `sentinelops_alerts_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* Live Polling */
function updateLiveUi(statusData) {
  state.lastStatus = statusData;

  // Sidebar & Settings RTSP source sync
  const maskedSrc = statusData.masked_source || maskRtspUrl(statusData.source);
  el("sidebarMaskedUrl").textContent = maskedSrc;
  const rtspInput = el("rtspUrlInput");
  if (document.activeElement !== rtspInput && !rtspInput.dataset.dirty) {
    rtspInput.value = statusData.source || "";
  }
  const settingsStreamEl = el("settingsStreamStatus");
  if (settingsStreamEl) {
    if (statusData.stream_status === "connected") {
      settingsStreamEl.className = "settings-stream-status mono status-ok";
      settingsStreamEl.textContent = `Connected: ${maskedSrc}`;
    } else if (statusData.stream_status === "connecting") {
      settingsStreamEl.className = "settings-stream-status mono";
      settingsStreamEl.textContent = statusData.stream_error || `Connecting to ${maskedSrc}...`;
    } else {
      settingsStreamEl.className = "settings-stream-status mono status-err";
      settingsStreamEl.textContent = statusData.stream_error || `Offline (${maskedSrc})`;
    }
  }

  // Sync threshold sliders & zone unless user is editing
  if (document.activeElement !== el("personConfSlider") && statusData.person_conf_threshold != null) {
    el("personConfSlider").value = statusData.person_conf_threshold;
    el("personConfVal").textContent = Number(statusData.person_conf_threshold).toFixed(2);
  }
  if (document.activeElement !== el("faceMatchSlider") && statusData.face_match_threshold != null) {
    el("faceMatchSlider").value = statusData.face_match_threshold;
    el("faceMatchVal").textContent = Number(statusData.face_match_threshold).toFixed(2);
  }
  if (document.activeElement !== el("debugRecognitionToggle") && statusData.debug_recognition != null) {
    el("debugRecognitionToggle").checked = Boolean(statusData.debug_recognition);
  }
  if (document.activeElement !== el("debugOverlayToggle") && statusData.debug_overlay != null) {
    el("debugOverlayToggle").checked = Boolean(statusData.debug_overlay);
  }
  if (document.activeElement !== el("debugIdentityLogToggle") && statusData.debug_identity_log != null) {
    el("debugIdentityLogToggle").checked = Boolean(statusData.debug_identity_log);
  }
  if (document.activeElement !== el("alertRepeatInput") && statusData.alert_repeat_seconds != null) {
    el("alertRepeatInput").value = String(statusData.alert_repeat_seconds);
  }
  if (el("unverifiedDelayInput") && document.activeElement !== el("unverifiedDelayInput") && statusData.unverified_to_unauth_seconds != null) {
    el("unverifiedDelayInput").value = String(statusData.unverified_to_unauth_seconds);
  }
  const zoneInput = el("zonePolygonInput");
  if (document.activeElement !== zoneInput && !zoneInput.dataset.dirty && statusData.zone_polygon != null) {
    zoneInput.value = statusData.zone_polygon;
  }
  if ("register_zone" in statusData) {
    state.registerZone = statusData.register_zone || null;
    syncRegZoneBadgeUi();
  }

  // Sync Telegram status (sidebar + topbar + banner + Settings)
  const tg = statusData.telegram || {};
  if (!state.telegramTogglePending && tg.enabled != null) {
    syncTelegramToggleUi(Boolean(tg.enabled));
  }
  const tgPaused = tg.enabled === false;
  const tgDot = el("sidebarTelegramDot");
  const tgBadge = el("telegramStatusBadge");
  if (tg.status === "connected" || (tg.configured && tgPaused)) {
    tgDot.className = tgPaused ? "dot dot-red" : "dot dot-green";
    if (tgPaused) {
      el("sidebarTelegramStatus").textContent = "Telegram: PAUSED";
      tgBadge.className = "settings-tag tag-error";
      tgBadge.textContent = "PAUSED";
      el("telegramStatusLine").textContent = "Telegram: PAUSED — phone alerts are turned OFF (manual test still works)";
    } else {
      const extra = tg.sent_count ? ` • Sent ${tg.sent_count}${tg.last_alert_time ? ` (${tg.last_alert_time})` : ""}` : "";
      el("sidebarTelegramStatus").textContent = `Telegram: connected${extra}`;
      tgBadge.className = "settings-tag tag-live";
      tgBadge.textContent = "connected";
      el("telegramStatusLine").textContent = tg.bot_username
        ? `Telegram: connected (@${tg.bot_username}) • Sent: ${tg.sent_count || 0}${tg.last_alert_time ? ` • Last alert: ${tg.last_alert_time}` : ""}`
        : "Telegram: connected";
    }
  } else if (tg.status === "error") {
    tgDot.className = "dot dot-red";
    el("sidebarTelegramStatus").textContent = tgPaused ? "Telegram: PAUSED" : "Telegram: error";
    tgBadge.className = "settings-tag tag-error";
    tgBadge.textContent = tgPaused ? "PAUSED" : "error";
    el("telegramStatusLine").textContent = `Telegram: error (${tg.last_error || "check .env / network"})`;
  } else {
    tgDot.className = "dot dot-muted";
    el("sidebarTelegramStatus").textContent = tgPaused ? "Telegram: PAUSED" : "Telegram: not configured";
    tgBadge.className = tgPaused ? "settings-tag tag-error" : "settings-tag tag-muted";
    tgBadge.textContent = tgPaused ? "PAUSED" : "not configured";
    el("telegramStatusLine").textContent = "Telegram: not configured (set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in .env)";
  }

  if (document.activeElement !== el("telegramRepeatInput") && tg.repeat_seconds != null) {
    el("telegramRepeatInput").value = String(tg.repeat_seconds);
  }
  if (document.activeElement !== el("telegramNotifyLeftToggle") && tg.notify_left != null) {
    el("telegramNotifyLeftToggle").checked = Boolean(tg.notify_left);
  }

  // Top bar Online/Offline pill + Video Live badge
  const pill = el("onlinePill");
  const liveBadge = el("videoLiveBadge");
  pill.className = "status-pill";
  if (statusData.stream_status === "connected") {
    pill.classList.add("status-online");
    el("onlineText").textContent = "Online";
    liveBadge.classList.remove("offline");
    el("videoLiveLabel").textContent = "LIVE";
    el("kpiCamStatus").textContent = "Online";
  } else if (
    statusData.stream_status === "reconnecting" ||
    statusData.stream_status === "disconnected" ||
    statusData.stream_status === "offline"
  ) {
    pill.classList.add("status-offline");
    el("onlineText").textContent = "Offline";
    liveBadge.classList.add("offline");
    el("videoLiveLabel").textContent = "OFFLINE";
    el("kpiCamStatus").textContent = "Reconnecting";
  } else {
    pill.classList.add("status-connecting");
    el("onlineText").textContent = "Connecting...";
    liveBadge.classList.add("offline");
    el("videoLiveLabel").textContent = "CONNECTING";
    el("kpiCamStatus").textContent = "Connecting";
  }
  syncModalCameraOverlay();

  // Video FPS chip & KPIs
  const streamFps = Number(statusData.stream_fps || 0).toFixed(1);
  const aiFps = Number(statusData.ai_fps || 0).toFixed(1);
  el("videoFpsChip").textContent = `${streamFps} FPS • AI ${aiFps} FPS`;

  const authCount = statusData.authorized_count || 0;
  const unauthCount = statusData.unauthorized_count || 0;
  const tracks = statusData.tracks || [];
  const authNames = tracks.filter((t) => t.status === "authorized").map((t) => t.name);

  el("kpiAuthorized").textContent = String(authCount);
  el("kpiAuthorizedSub").textContent = authNames.length ? authNames.join(", ") : "No verified person in frame";

  el("kpiUnauthorized").textContent = String(unauthCount);
  el("kpiUnauthorizedSub").textContent = unauthCount > 0 ? "Active security alert" : "Perimeter secure";

  el("kpiAiFps").textContent = `${aiFps} FPS`;
  el("kpiAiLatency").textContent = statusData.ai_latency_ms ? `${statusData.ai_latency_ms} ms inference` : "Warming up...";

  el("kpiCamFps").textContent = `${streamFps} FPS`;
  el("kpiCamRes").textContent = statusData.resolution && statusData.resolution !== "—" ? statusData.resolution : "Waiting for stream";

  // Security banner + glowing video border + manual confirm button visibility
  const banner = el("securityBanner");
  const videoCard = el("videoCard");
  const unauthTracks = tracks.filter((t) => t.status === "unauthorized");
  const verifyingCount = statusData.verifying_count ?? tracks.filter((t) => t.status === "verifying").length;
  if (el("manualConfirmBtn")) {
    el("manualConfirmBtn").classList.toggle("hidden", unauthTracks.length === 0 || state.people.length === 0);
  }
  if (el("liveStream")) {
    el("liveStream").classList.toggle("can-confirm", unauthTracks.length > 0 && state.people.length > 0);
  }

  if (unauthCount > 0) {
    banner.className = "security-banner alert";
    el("bannerTitle").textContent = "UNAUTHORIZED PERSON DETECTED";
    const hasUnmatched = unauthTracks.some((t) => t.face_status === "unmatched");
    el("bannerReason").textContent = hasUnmatched
      ? `${unauthCount} unrecognized face(s) in view`
      : `${unauthCount} unauthorized person(s) in view`;
    videoCard.classList.add("alert-glow");
  } else {
    banner.className = "security-banner secure";
    el("bannerTitle").textContent = "SECURE";
    if (authCount > 0 && verifyingCount > 0) {
      el("bannerReason").textContent = `${authCount} authorized person(s) verified • ${verifyingCount} unverified verifying`;
    } else if (verifyingCount > 0) {
      el("bannerReason").textContent = `${verifyingCount} unverified person(s) verifying...`;
    } else if (authCount > 0) {
      el("bannerReason").textContent = `${authCount} authorized person(s) verified in view`;
    } else {
      el("bannerReason").textContent = "All clear — active person & face monitoring";
    }
    videoCard.classList.remove("alert-glow");
  }
}

function getLiveStreamNormalizedCoords(clientX, clientY) {
  const img = el("liveStream");
  if (!img || !img.naturalWidth || !img.naturalHeight) return null;
  const rect = img.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const iw = img.naturalWidth;
  const ih = img.naturalHeight;
  const rx = clientX - rect.left;
  const ry = clientY - rect.top;
  if (state.videoFitMode === "contain") {
    const scale = Math.min(rect.width / iw, rect.height / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    const ox = (rect.width - dw) * 0.5;
    const oy = (rect.height - dh) * 0.5;
    const nx = (rx - ox) / Math.max(1, dw);
    const ny = (ry - oy) / Math.max(1, dh);
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
    return [nx, ny];
  }
  const scale = Math.max(rect.width / iw, rect.height / ih);
  const dw = iw * scale;
  const dh = ih * scale;
  const ox = (rect.width - dw) * 0.5;
  const oy = (rect.height - dh) * 0.5;
  const nx = Math.max(0, Math.min(1, (rx - ox) / Math.max(1, dw)));
  const ny = Math.max(0, Math.min(1, (ry - oy) / Math.max(1, dh)));
  return [nx, ny];
}

function openManualConfirmModal(preselectedTrackId = null) {
  const unauth = (state.lastStatus?.tracks || []).filter((t) => t.status === "unauthorized");
  if (unauth.length === 0) {
    showToast("No unauthorized person in view to confirm.", "info");
    return;
  }
  if (!state.people || state.people.length === 0) {
    showToast("Register a person first before using manual confirm.", "info");
    return;
  }
  const tSel = el("manualTrackSelect");
  const pSel = el("manualPersonSelect");
  tSel.innerHTML = "";
  unauth.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = String(t.track_id);
    opt.textContent = `Track #${t.track_id} (Unauthorized)`;
    tSel.appendChild(opt);
  });
  if (preselectedTrackId != null && unauth.some((t) => t.track_id === preselectedTrackId)) {
    tSel.value = String(preselectedTrackId);
  }
  pSel.innerHTML = "";
  state.people.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    pSel.appendChild(opt);
  });
  el("manualConfirmModal").classList.remove("hidden");
}

function closeManualConfirmModal() {
  el("manualConfirmModal").classList.add("hidden");
}

async function pollStatusAndEvents() {
  try {
    const [statusData, eventsData] = await Promise.all([
      apiJson("/api/status"),
      apiJson("/api/events?filter=unauthorized"),
    ]);

    updateLiveUi(statusData);

    const events = (eventsData.events || []).filter((ev) => ev && ev.status === "unauthorized");
    if (events.length > 0 && events[0].id !== state.lastTopEventId) {
      if (state.lastTopEventId !== null && events[0].status === "unauthorized") {
        playAlertBeep();
        showToast(`UNAUTHORIZED: ${events[0].detail} (${events[0].timestamp})`, "error");
        if (state.activePage !== "alertsPage") {
          state.unreadAlerts += 1;
          updateAlertsBadge();
        }
      }
      state.lastTopEventId = events[0].id;
    }
    renderAlertsTimeline(events);
  } catch {
    el("onlinePill").className = "status-pill status-offline";
    el("onlineText").textContent = "Offline";
  }
}

async function triggerCameraReconnect(btn = null) {
  if (btn) btn.disabled = true;
  try {
    await apiJson("/api/stream/reconnect", { method: "POST" });
    showToast("Reconnecting camera stream...", "info");
    pollStatusAndEvents();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function clearRegistrationZone() {
  try {
    await apiJson("/api/register/zone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reset: true }),
    });
    state.registerZone = null;
    state.zoneDraft = null;
    if (!el("regZoneModal").classList.contains("hidden")) {
      renderZoneEditorBox();
    }
    syncRegZoneBadgeUi();
    startModalPreviewStream();
    startPreviewStatusPoll();
    showToast("Registration zone cleared.", "info");
  } catch (err) {
    showToast(err.message, "error");
  }
}

function initListeners() {
  // Sidebar navigation & collapse
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  if (state.sidebarCollapsed) {
    el("appLayout").classList.add("collapsed");
  }

  el("sidebarCollapseBtn").addEventListener("click", () => {
    state.sidebarCollapsed = !state.sidebarCollapsed;
    el("appLayout").classList.toggle("collapsed", state.sidebarCollapsed);
    localStorage.setItem("sentinel_sidebar_collapsed", state.sidebarCollapsed ? "1" : "0");
  });

  el("mobileMenuBtn").addEventListener("click", () => {
    el("appLayout").classList.add("drawer-open");
    el("drawerBackdrop").classList.remove("hidden");
  });
  el("drawerBackdrop").addEventListener("click", closeMobileDrawer);

  // Top bar actions
  applyTheme(state.theme);
  el("themeToggleBtn").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });

  syncSoundUi();
  const toggleSound = () => {
    state.soundEnabled = !state.soundEnabled;
    syncSoundUi();
    if (state.soundEnabled) playAlertBeep();
  };
  el("soundToggleBtn").addEventListener("click", toggleSound);
  el("settingsSoundToggle").addEventListener("change", () => {
    state.soundEnabled = el("settingsSoundToggle").checked;
    syncSoundUi();
    if (state.soundEnabled) playAlertBeep();
  });

  applyVideoFitMode(state.videoFitMode);
  el("videoFitToggleBtn").addEventListener("click", () => {
    applyVideoFitMode(state.videoFitMode === "contain" ? "cover" : "contain");
  });

  el("topbarTelegramBtn").addEventListener("click", () => {
    setTelegramEnabled(!state.telegramEnabled);
  });
  el("resumeTelegramBannerBtn").addEventListener("click", () => {
    setTelegramEnabled(true);
  });

  el("fullscreenBtn").addEventListener("click", () => {
    const stage = el("videoStage");
    if (!document.fullscreenElement) {
      stage.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  });

  // Live view quick register
  el("quickRegisterBtn").addEventListener("click", () => openRegisterModal(null, null, false));

  // Register modal
  el("openRegisterModalBtn").addEventListener("click", () => openRegisterModal(null, null, false));
  el("closeRegisterModalBtn").addEventListener("click", () => closeRegisterModal(true));
  el("cancelRegisterModalBtn").addEventListener("click", () => closeRegisterModal(true));
  document.querySelectorAll(".reg-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchRegTab(btn.dataset.regTab));
  });
  el("captureLiveBtn").addEventListener("click", startAutoCapture);
  el("openRegZoneEditorBtn").addEventListener("click", openRegZoneModal);
  el("editRegZoneCornerBtn").addEventListener("click", openRegZoneModal);
  el("modalResetZoneBtn").addEventListener("click", clearRegistrationZone);
  el("modalReconnectBtn").addEventListener("click", () => triggerCameraReconnect(el("modalReconnectBtn")));
  el("modalBarReconnectBtn").addEventListener("click", () => triggerCameraReconnect(el("modalBarReconnectBtn")));
  el("regFullCamToggle").addEventListener("change", () => {
    state.regUseFullFrame = el("regFullCamToggle").checked;
    syncRegZoneBadgeUi();
    pushPreviewConfig({ use_full_frame: state.regUseFullFrame });
    startModalPreviewStream();
    startPreviewStatusPoll();
  });
  el("closeRegZoneModalBtn").addEventListener("click", closeRegZoneModal);
  el("cancelRegZoneBtn").addEventListener("click", closeRegZoneModal);
  el("regZoneModal").addEventListener("click", (e) => {
    if (e.target === el("regZoneModal")) closeRegZoneModal();
  });
  el("showRegZoneToggle").addEventListener("change", () => {
    state.showRegZoneOnLive = el("showRegZoneToggle").checked;
    pushPreviewConfig({ show_zone: state.showRegZoneOnLive });
  });

  // Mouse & Touch rectangle drag / move / resize on full camera snapshot
  const getNormStagePt = (ev) => {
    const rect = el("zoneEditorStage").getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    return {
      nx: Math.max(0, Math.min(1, (ev.clientX - rect.left) / w)),
      ny: Math.max(0, Math.min(1, (ev.clientY - rect.top) / h)),
    };
  };

  el("zoneEditorStage").addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    e.preventDefault();
    el("zoneEditorStage").setPointerCapture?.(e.pointerId);
    const pt = getNormStagePt(e);
    const handleEl = e.target.closest?.(".zone-handle");
    if (handleEl && state.zoneDraft) {
      state.zoneDragState = {
        mode: "handle",
        handle: handleEl.dataset.handle,
        startDraft: { ...state.zoneDraft },
        prevDraft: { ...state.zoneDraft },
      };
      return;
    }
    if (e.target.closest?.("#zoneSelectionBox") && state.zoneDraft) {
      state.zoneDragState = {
        mode: "move",
        startPt: pt,
        startDraft: { ...state.zoneDraft },
        prevDraft: { ...state.zoneDraft },
      };
      return;
    }
    state.zoneDragState = {
      mode: "create",
      startPt: pt,
      prevDraft: state.zoneDraft ? { ...state.zoneDraft } : null,
    };
    state.zoneDraft = { x1: pt.nx, y1: pt.ny, x2: pt.nx, y2: pt.ny };
    renderZoneEditorBox();
  });

  el("zoneEditorStage").addEventListener("pointermove", (e) => {
    const ds = state.zoneDragState;
    if (!ds) return;
    e.preventDefault();
    const pt = getNormStagePt(e);
    const MIN_D = 0.04;
    if (ds.mode === "create") {
      state.zoneDraft = {
        x1: Math.min(ds.startPt.nx, pt.nx),
        y1: Math.min(ds.startPt.ny, pt.ny),
        x2: Math.max(ds.startPt.nx, pt.nx),
        y2: Math.max(ds.startPt.ny, pt.ny),
      };
    } else if (ds.mode === "move") {
      const bw = ds.startDraft.x2 - ds.startDraft.x1;
      const bh = ds.startDraft.y2 - ds.startDraft.y1;
      const nx1 = Math.max(0, Math.min(1 - bw, ds.startDraft.x1 + (pt.nx - ds.startPt.nx)));
      const ny1 = Math.max(0, Math.min(1 - bh, ds.startDraft.y1 + (pt.ny - ds.startPt.ny)));
      state.zoneDraft = { x1: nx1, y1: ny1, x2: nx1 + bw, y2: ny1 + bh };
    } else if (ds.mode === "handle") {
      const d = { ...ds.startDraft };
      const h = ds.handle;
      if (h.includes("w")) d.x1 = Math.max(0, Math.min(d.x2 - MIN_D, pt.nx));
      if (h.includes("e")) d.x2 = Math.min(1, Math.max(d.x1 + MIN_D, pt.nx));
      if (h.includes("n")) d.y1 = Math.max(0, Math.min(d.y2 - MIN_D, pt.ny));
      if (h.includes("s")) d.y2 = Math.min(1, Math.max(d.y1 + MIN_D, pt.ny));
      state.zoneDraft = d;
    }
    renderZoneEditorBox();
  });

  const endZoneDrag = (e) => {
    const ds = state.zoneDragState;
    if (!ds) return;
    state.zoneDragState = null;
    try {
      el("zoneEditorStage").releasePointerCapture?.(e.pointerId);
    } catch {
      // Ignore if not captured
    }
    if (state.zoneDraft) {
      const w = state.zoneDraft.x2 - state.zoneDraft.x1;
      const h = state.zoneDraft.y2 - state.zoneDraft.y1;
      if (w < 0.04 || h < 0.04) {
        state.zoneDraft = ds.prevDraft;
        renderZoneEditorBox();
        if (ds.mode === "create") {
          el("zoneCoordsText").textContent = "Drag a slightly larger rectangle on the snapshot";
        }
      }
    }
  };
  el("zoneEditorStage").addEventListener("pointerup", endZoneDrag);
  el("zoneEditorStage").addEventListener("pointercancel", endZoneDrag);

  el("saveRegZoneBtn").addEventListener("click", async () => {
    if (!state.zoneDraft) return;
    try {
      const res = await apiJson("/api/register/zone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          x1: Number(state.zoneDraft.x1.toFixed(4)),
          y1: Number(state.zoneDraft.y1.toFixed(4)),
          x2: Number(state.zoneDraft.x2.toFixed(4)),
          y2: Number(state.zoneDraft.y2.toFixed(4)),
        }),
      });
      state.registerZone = res.register_zone || null;
      state.regUseFullFrame = false;
      syncRegZoneBadgeUi();
      closeRegZoneModal();
      startModalPreviewStream();
      startPreviewStatusPoll();
      showToast("Registration zone saved.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el("resetRegZoneBtn").addEventListener("click", clearRegistrationZone);

  el("regZoomSlider").addEventListener("input", (e) => {
    state.regZoom = Math.max(1.0, Math.min(4.0, parseFloat(e.target.value) || 1.0));
    el("regZoomVal").textContent = `${state.regZoom.toFixed(1)}x`;
    pushPreviewConfig();
  });
  document.querySelectorAll(".reg-follow-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.regAutoFollow = btn.dataset.follow === "1";
      syncPreviewControlsUi();
      pushPreviewConfig();
    });
  });
  el("multiPhotoUploadInput").addEventListener("change", handleMultiPhotoSelect);
  el("clearUploadFilesBtn").addEventListener("click", clearUploadSelection);
  el("uploadRegisterBtn").addEventListener("click", submitBatchUpload);
  el("personNameInput").addEventListener("input", updateRegisterButtonState);
  el("searchPeopleInput").addEventListener("input", renderPeopleGrid);

  // Gallery modal
  el("closeGalleryModalBtn").addEventListener("click", closeGalleryModal);
  el("galleryModal").addEventListener("click", (e) => {
    if (e.target === el("galleryModal")) closeGalleryModal();
  });
  el("galleryAddMoreBtn").addEventListener("click", () => {
    if (!state.galleryPerson) return;
    const target = state.galleryPerson;
    closeGalleryModal();
    openRegisterModal(target.id, target.name, true);
  });

  // Delete confirm modal
  el("closeDeleteModalBtn").addEventListener("click", closeDeleteModal);
  el("cancelDeleteBtn").addEventListener("click", closeDeleteModal);
  el("confirmDeleteBtn").addEventListener("click", async () => {
    const target = state.deleteTarget;
    if (!target) return;
    try {
      if (target.type === "person") {
        await apiJson(`/api/persons/${encodeURIComponent(target.person.id)}`, { method: "DELETE" });
        showToast(`Deleted "${target.person.name}" and saved photos.`, "info");
        closeDeleteModal();
        await loadPersons();
      } else if (target.type === "photo") {
        await apiJson(
          `/api/people/${encodeURIComponent(target.personKey)}/photos/${encodeURIComponent(target.filename)}`,
          { method: "DELETE" }
        );
        showToast("Deleted photo and embedding.", "info");
        closeDeleteModal();
        await Promise.all([loadPersons(), refreshGalleryModal()]);
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Lightbox modal
  el("closeLightboxBtn").addEventListener("click", closeLightbox);
  el("lightboxModal").addEventListener("click", (e) => {
    if (e.target === el("lightboxModal")) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!el("regZoneModal").classList.contains("hidden")) {
        closeRegZoneModal();
        return;
      }
      closeLightbox();
      closeDeleteModal();
      closeGalleryModal();
      closeRegisterModal(true);
    }
  });

  window.addEventListener("beforeunload", () => {
    if (!el("registerModal").classList.contains("hidden") && navigator.sendBeacon) {
      const blob = new Blob([JSON.stringify({ modal_open: false })], { type: "application/json" });
      navigator.sendBeacon("/api/register/preview-config", blob);
    }
  });

  el("exportCsvBtn").addEventListener("click", exportAlertsCsv);
  el("clearEventsBtn").addEventListener("click", async () => {
    try {
      await apiJson("/api/events", { method: "DELETE" });
      state.lastTopEventId = null;
      state.unreadAlerts = 0;
      updateAlertsBadge();
      pollStatusAndEvents();
      showToast("Cleared alert log.", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Settings: Camera Source & Thresholds
  el("rtspUrlInput").addEventListener("input", () => {
    el("rtspUrlInput").dataset.dirty = "1";
  });

  el("sourcePreset").addEventListener("change", (e) => {
    if (e.target.value === "webcam") {
      el("rtspUrlInput").value = "0";
    } else {
      const current = state.lastStatus?.source || "";
      el("rtspUrlInput").value = current && !/^\d+$/.test(current) ? current : "";
    }
    el("rtspUrlInput").dataset.dirty = "1";
  });

  el("connectSourceBtn").addEventListener("click", async () => {
    const source = el("rtspUrlInput").value.trim();
    if (!source) return;
    try {
      await apiJson("/api/stream/source", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      delete el("rtspUrlInput").dataset.dirty;
      showToast("Camera source updated.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el("reconnectBtn").addEventListener("click", () => triggerCameraReconnect(el("reconnectBtn")));

  let thresholdTimer = null;
  const syncThresholds = () => {
    const personVal = parseFloat(el("personConfSlider").value);
    const faceVal = parseFloat(el("faceMatchSlider").value);
    el("personConfVal").textContent = personVal.toFixed(2);
    el("faceMatchVal").textContent = faceVal.toFixed(2);
    clearTimeout(thresholdTimer);
    thresholdTimer = setTimeout(() => {
      apiJson("/api/settings/thresholds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          person_conf_threshold: personVal,
          face_match_threshold: faceVal,
        }),
      }).catch(() => {});
    }, 150);
  };
  el("personConfSlider").addEventListener("input", syncThresholds);
  el("faceMatchSlider").addEventListener("input", syncThresholds);
  el("alertRepeatInput").addEventListener("change", () => {
    const repVal = Math.max(5, Math.min(3600, parseInt(el("alertRepeatInput").value || "60", 10) || 60));
    el("alertRepeatInput").value = String(repVal);
    apiJson("/api/settings/thresholds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alert_repeat_seconds: repVal }),
    })
      .then(() => showToast(`Alert repeat interval set to ${repVal}s.`, "success"))
      .catch((err) => showToast(err.message, "error"));
  });
  if (el("unverifiedDelayInput")) {
    el("unverifiedDelayInput").addEventListener("change", () => {
      const delayVal = Math.max(3, Math.min(120, parseInt(el("unverifiedDelayInput").value || "10", 10) || 10));
      el("unverifiedDelayInput").value = String(delayVal);
      apiJson("/api/settings/thresholds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ unverified_to_unauth_seconds: delayVal }),
      })
        .then(() => showToast(`Unverified delay set to ${delayVal}s.`, "success"))
        .catch((err) => showToast(err.message, "error"));
    });
  }
  el("debugRecognitionToggle").addEventListener("change", () => {
    apiJson("/api/settings/thresholds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ debug_recognition: el("debugRecognitionToggle").checked }),
    }).then(() => {
      showToast(
        el("debugRecognitionToggle").checked ? "Debug recognition logging enabled." : "Debug recognition logging paused.",
        "info"
      );
    }).catch(() => {});
  });
  if (el("debugOverlayToggle")) {
    el("debugOverlayToggle").addEventListener("change", () => {
      apiJson("/api/settings/thresholds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ debug_overlay: el("debugOverlayToggle").checked }),
      }).then(() => {
        showToast(
          el("debugOverlayToggle").checked ? "Debug video overlay enabled." : "Debug video overlay disabled.",
          "info"
        );
      }).catch(() => {});
    });
  }
  if (el("debugIdentityLogToggle")) {
    el("debugIdentityLogToggle").addEventListener("change", () => {
      apiJson("/api/settings/thresholds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ debug_identity_log: el("debugIdentityLogToggle").checked }),
      }).then(() => {
        showToast(
          el("debugIdentityLogToggle").checked ? "Debug identity log enabled." : "Debug identity log paused.",
          "info"
        );
      }).catch(() => {});
    });
  }

  // Settings: Zone Polygon
  el("zonePolygonInput").addEventListener("input", () => {
    el("zonePolygonInput").dataset.dirty = "1";
  });
  el("saveZoneBtn").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/settings/zone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_polygon: el("zonePolygonInput").value.trim() }),
      });
      delete el("zonePolygonInput").dataset.dirty;
      el("zonePolygonInput").value = res.zone_polygon || "";
      showToast(res.zone_polygon ? "Detection zone updated." : "Zone cleared (whole frame active).", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });
  el("clearZoneBtn").addEventListener("click", async () => {
    try {
      await apiJson("/api/settings/zone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ zone_polygon: "" }),
      });
      delete el("zonePolygonInput").dataset.dirty;
      el("zonePolygonInput").value = "";
      showToast("Zone cleared (monitoring whole frame).", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Settings: Telegram
  const syncTelegramExtraSettings = async () => {
    const repeatVal = Math.max(5, parseInt(el("telegramRepeatInput").value || "30", 10) || 30);
    el("telegramRepeatInput").value = String(repeatVal);
    try {
      await apiJson("/api/settings/telegram", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repeat_seconds: repeatVal,
          notify_left: el("telegramNotifyLeftToggle").checked,
        }),
      });
      showToast("Telegram settings saved.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  el("telegramToggle").addEventListener("change", () => {
    setTelegramEnabled(el("telegramToggle").checked);
  });
  el("telegramRepeatInput").addEventListener("change", syncTelegramExtraSettings);
  el("telegramNotifyLeftToggle").addEventListener("change", syncTelegramExtraSettings);

  el("sendTestTelegramBtn").addEventListener("click", async () => {
    el("sendTestTelegramBtn").disabled = true;
    try {
      const res = await apiJson("/api/test_telegram", { method: "POST" });
      showToast(res.message || "Test Telegram sent!", "success");
      pollStatusAndEvents();
    } catch (err) {
      showToast(err.message, "error");
      pollStatusAndEvents();
    } finally {
      el("sendTestTelegramBtn").disabled = false;
    }
  });

  // Live View: Manual Confirm (click red box or Confirm Person button)
  if (el("manualConfirmBtn")) {
    el("manualConfirmBtn").addEventListener("click", () => openManualConfirmModal());
  }
  if (el("liveStream")) {
    el("liveStream").addEventListener("click", (e) => {
      const coords = getLiveStreamNormalizedCoords(e.clientX, e.clientY);
      if (!coords) return;
      const [nx, ny] = coords;
      const hit = (state.lastStatus?.tracks || []).find(
        (t) =>
          t.status === "unauthorized" &&
          Array.isArray(t.bbox_norm) &&
          nx >= t.bbox_norm[0] &&
          nx <= t.bbox_norm[2] &&
          ny >= t.bbox_norm[1] &&
          ny <= t.bbox_norm[3]
      );
      if (hit) {
        openManualConfirmModal(hit.track_id);
      }
    });
  }
  if (el("closeManualConfirmBtn")) {
    el("closeManualConfirmBtn").addEventListener("click", closeManualConfirmModal);
    el("cancelManualConfirmBtn").addEventListener("click", closeManualConfirmModal);
    el("manualConfirmModal").addEventListener("click", (e) => {
      if (e.target === el("manualConfirmModal")) closeManualConfirmModal();
    });
    el("submitManualConfirmBtn").addEventListener("click", async () => {
      const trackId = parseInt(el("manualTrackSelect").value, 10);
      const personId = el("manualPersonSelect").value;
      if (!trackId || !personId) return;
      el("submitManualConfirmBtn").disabled = true;
      try {
        const res = await apiJson(`/api/tracks/${trackId}/manual_confirm`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ person_id: personId }),
        });
        closeManualConfirmModal();
        showToast(`Manually confirmed Track #${trackId} as ${res.person_name} (M).`, "success");
        pollStatusAndEvents();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        el("submitManualConfirmBtn").disabled = false;
      }
    });
  }

  // Auto-retry MJPEG stream on drop
  el("liveStream").addEventListener("error", () => {
    setTimeout(() => {
      el("liveStream").src = `/video_feed?t=${Date.now()}`;
    }, 1500);
  });
}

initListeners();
loadTelegramEnabledState();
loadRegisterZone();
updateClock();
setInterval(updateClock, 1000);
loadPersons();
pollStatusAndEvents();
setInterval(pollStatusAndEvents, 750);
