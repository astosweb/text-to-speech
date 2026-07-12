/* ── Tabs ─────────────────────────────── */
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".panel");

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`${tab.dataset.tab}-panel`).classList.add("active");
  });
});

/* ── Helpers ──────────────────────────── */
function showStatus(el, message, type) {
  el.textContent = message;
  el.className = `status ${type}`;
  el.classList.remove("hidden");
}

function hide(el) {
  el.classList.add("hidden");
}

function setBusy(button, busy) {
  button.disabled = busy;
  button.querySelector(".spinner")?.classList.toggle("hidden", !busy);
}

function parseError(res, errBody) {
  const detail = errBody.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${d.loc?.slice(1).join(".") || "field"}: ${d.msg}`).join(", ");
  }
  return res.statusText;
}

function formatTs(seconds) {
  const m = Math.floor(seconds / 60);
  const s = (seconds % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

/* ── Engine status pill ───────────────── */
const enginePill = document.getElementById("engine-status");
const enginePillText = document.getElementById("engine-status-text");
let engineDevice = "cpu";
let engineReady = false;
let enginePollTimer = null;

async function pollEngine() {
  clearTimeout(enginePollTimer);
  try {
    const info = await fetch("/ready").then((r) => r.json());
    engineDevice = info.device || "cpu";
    engineReady = !!info.tts_loaded;
    if (info.preload_error && !engineReady) {
      enginePill.className = "status-pill error";
      enginePillText.textContent = t("status_error");
    } else if (engineReady) {
      enginePill.className = "status-pill ready";
      enginePillText.textContent = t("status_ready", { device: engineDevice.toUpperCase() });
    } else {
      enginePill.className = "status-pill loading";
      enginePillText.textContent = t("status_loading", { device: engineDevice.toUpperCase() });
      enginePollTimer = setTimeout(pollEngine, 4000);
    }
  } catch {
    enginePill.className = "status-pill error";
    enginePillText.textContent = t("status_error");
    enginePollTimer = setTimeout(pollEngine, 8000);
  }
}

/* ── Language selects ─────────────────── */
const PINNED_LANGS = ["en", "tr"];
let ttsLanguages = [];

function fillLanguageSelect(select, { autoOption = false } = {}) {
  const current = select.value;
  const ordered = [
    ...PINNED_LANGS.filter((l) => ttsLanguages.includes(l)),
    ...ttsLanguages.filter((l) => !PINNED_LANGS.includes(l)),
  ];
  select.innerHTML = "";
  if (autoOption) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = t("opt_auto");
    select.appendChild(opt);
  }
  for (const lang of ordered) {
    const opt = document.createElement("option");
    opt.value = lang;
    opt.textContent = `${langName(lang)} (${lang})`;
    select.appendChild(opt);
  }
  select.value = current || (autoOption ? "" : "en");
  if (!select.value && !autoOption) select.value = "en";
}

async function loadLanguages() {
  const data = await fetch("/languages").then((r) => r.json());
  ttsLanguages = data.languages;
  fillLanguageSelect(document.getElementById("tts-language"));
  fillLanguageSelect(document.getElementById("ft-language"));
  fillLanguageSelect(document.getElementById("stt-language"), { autoOption: true });
}

/* ── Voice picker ─────────────────────── */
const voicePicker = document.getElementById("voice-picker");
const voiceSource = document.getElementById("voice-source");
let savedVoices = [];
let exampleVoices = [];
let selectedVoice = { type: "default" };

const PLAY_SVG = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13l11-6.5-11-6.5Z"/></svg>';
const TRASH_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';

let voicePreviewAudio = null;

function playVoicePreview(url) {
  if (voicePreviewAudio) voicePreviewAudio.pause();
  voicePreviewAudio = new Audio(url);
  voicePreviewAudio.play();
}

function voiceOptionEl({ name, desc, selected, onSelect, previewUrl, onDelete }) {
  const el = document.createElement("div");
  el.className = `voice-option${selected ? " selected" : ""}`;
  el.setAttribute("role", "button");
  el.tabIndex = 0;

  const nameEl = document.createElement("span");
  nameEl.className = "voice-name";
  nameEl.textContent = name;
  el.appendChild(nameEl);

  const descEl = document.createElement("span");
  descEl.className = "voice-desc";
  descEl.textContent = desc;
  el.appendChild(descEl);

  if (previewUrl || onDelete) {
    const actions = document.createElement("div");
    actions.className = "voice-actions";
    if (previewUrl) {
      const play = document.createElement("button");
      play.type = "button";
      play.className = "voice-icon-btn";
      play.innerHTML = PLAY_SVG;
      play.addEventListener("click", (e) => {
        e.stopPropagation();
        playVoicePreview(previewUrl);
      });
      actions.appendChild(play);
    }
    if (onDelete) {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "voice-icon-btn delete";
      del.innerHTML = TRASH_SVG;
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        onDelete();
      });
      actions.appendChild(del);
    }
    el.appendChild(actions);
  }

  el.addEventListener("click", onSelect);
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect();
    }
  });
  return el;
}

function presetDesc(voice) {
  if (voice.settings?.language) {
    return t("voice_preset_desc", { lang: langName(voice.settings.language) });
  }
  return new Date(voice.created_at).toLocaleDateString();
}

function collectCurrentSettings() {
  const finetuneId = document.getElementById("tts-finetune").value;
  return {
    voice: { ...selectedVoice },
    language: document.getElementById("tts-language").value,
    format: document.getElementById("tts-format").value,
    finetune_id: finetuneId || null,
    speed: parseFloat(speedInput.value),
    pitch: parseInt(document.getElementById("tts-pitch").value, 10),
    volume: parseFloat(document.getElementById("tts-volume").value),
    sentence_pause_ms: parseInt(document.getElementById("tts-sentence-pause").value, 10),
    split_sentences: document.getElementById("tts-split-sentences").checked,
    trim_silence: document.getElementById("tts-trim-silence").checked,
    normalize: document.getElementById("tts-normalize").checked,
    fade: document.getElementById("tts-fade").checked,
    denoise: document.getElementById("tts-denoise").checked,
    denoise_speaker: document.getElementById("tts-denoise-speaker").checked,
    mp3_bitrate: parseInt(document.getElementById("tts-mp3-bitrate").value, 10),
    temperature: parseFloat(document.getElementById("tts-temperature").value),
    top_p: parseFloat(document.getElementById("tts-top-p").value),
    repetition_penalty: parseFloat(document.getElementById("tts-repetition-penalty").value),
    top_k: parseInt(document.getElementById("tts-top-k").value, 10),
    length_penalty: parseFloat(document.getElementById("tts-length-penalty").value),
  };
}

function applyVoiceSettings(settings) {
  if (!settings) return;

  if (settings.language) document.getElementById("tts-language").value = settings.language;
  if (settings.format) document.getElementById("tts-format").value = settings.format;
  updateMp3BitrateVisibility();
  document.getElementById("tts-finetune").value = settings.finetune_id || "";

  speedInput.value = settings.speed ?? TTS_DEFAULTS.speed;
  document.getElementById("tts-pitch").value = settings.pitch ?? TTS_DEFAULTS.pitch;
  document.getElementById("tts-volume").value = settings.volume ?? TTS_DEFAULTS.volume;
  document.getElementById("tts-sentence-pause").value =
    settings.sentence_pause_ms ?? TTS_DEFAULTS.sentence_pause_ms;
  document.getElementById("tts-split-sentences").checked =
    settings.split_sentences ?? TTS_DEFAULTS.split_sentences;
  document.getElementById("tts-trim-silence").checked =
    settings.trim_silence ?? TTS_DEFAULTS.trim_silence;
  document.getElementById("tts-normalize").checked = settings.normalize ?? TTS_DEFAULTS.normalize;
  document.getElementById("tts-fade").checked = settings.fade ?? TTS_DEFAULTS.fade;
  document.getElementById("tts-denoise").checked = settings.denoise ?? TTS_DEFAULTS.denoise;
  document.getElementById("tts-denoise-speaker").checked =
    settings.denoise_speaker ?? TTS_DEFAULTS.denoise_speaker;
  document.getElementById("tts-mp3-bitrate").value = settings.mp3_bitrate ?? TTS_DEFAULTS.mp3_bitrate;
  document.getElementById("tts-temperature").value = settings.temperature ?? TTS_DEFAULTS.temperature;
  document.getElementById("tts-top-p").value = settings.top_p ?? TTS_DEFAULTS.top_p;
  document.getElementById("tts-repetition-penalty").value =
    settings.repetition_penalty ?? TTS_DEFAULTS.repetition_penalty;
  document.getElementById("tts-top-k").value = settings.top_k ?? TTS_DEFAULTS.top_k;
  document.getElementById("tts-length-penalty").value = settings.length_penalty ?? TTS_DEFAULTS.length_penalty;

  for (const { input, valueEl, format } of ttsSliders) {
    valueEl.textContent = format(parseFloat(input.value));
  }

  if (settings.voice) {
    selectedVoice = { ...settings.voice };
  }
  renderVoicePicker();
}

function renderVoicePicker() {
  voicePicker.innerHTML = "";

  voicePicker.appendChild(
    voiceOptionEl({
      name: t("voice_default"),
      desc: t("voice_default_desc"),
      selected: selectedVoice.type === "default",
      onSelect: () => selectVoice({ type: "default" }),
    })
  );

  for (const voice of exampleVoices) {
    voicePicker.appendChild(
      voiceOptionEl({
        name: voice.name,
        desc: langName(voice.language),
        selected: selectedVoice.type === "example" && selectedVoice.id === voice.id,
        previewUrl: voice.url,
        onSelect: () => selectVoice({ type: "example", id: voice.id }),
      })
    );
  }

  for (const voice of savedVoices) {
    voicePicker.appendChild(
      voiceOptionEl({
        name: voice.name,
        desc: presetDesc(voice),
        selected: selectedVoice.type === "saved" && selectedVoice.id === voice.id,
        previewUrl: voice.url,
        onSelect: () => {
          selectVoice({ type: "saved", id: voice.id });
          if (voice.settings) applyVoiceSettings(voice.settings);
        },
        onDelete: async () => {
          if (!confirm(t("delete_voice_confirm"))) return;
          await fetch(`/voices/${voice.id}`, { method: "DELETE" });
          if (selectedVoice.type === "saved" && selectedVoice.id === voice.id) {
            selectedVoice = { type: "default" };
          }
          await loadSavedVoices();
        },
      })
    );
  }

  voicePicker.appendChild(
    voiceOptionEl({
      name: t("voice_custom"),
      desc: t("voice_custom_desc"),
      selected: selectedVoice.type === "custom",
      onSelect: () => selectVoice({ type: "custom" }),
    })
  );

  voiceSource.classList.toggle("hidden", selectedVoice.type !== "custom");
}

function selectVoice(voice) {
  selectedVoice = voice;
  renderVoicePicker();
}

async function loadSavedVoices() {
  const data = await fetch("/voices").then((r) => r.json()).catch(() => ({ voices: [] }));
  savedVoices = data.voices;
  renderVoicePicker();
}

async function loadExampleVoices() {
  const data = await fetch("/examples/voices").then((r) => r.json()).catch(() => ({ voices: [] }));
  exampleVoices = data.voices;
  renderVoicePicker();
}

/* ── Recorders ────────────────────────── */
const sttRecorder = setupRecorderUI({
  recordBtn: document.getElementById("stt-record"),
  stopBtn: document.getElementById("stt-stop"),
  timerEl: document.getElementById("stt-timer"),
  previewEl: document.getElementById("stt-preview"),
  clearBtn: document.getElementById("stt-clear-rec"),
});

const ttsRecorder = setupRecorderUI({
  recordBtn: document.getElementById("tts-record"),
  stopBtn: document.getElementById("tts-stop"),
  timerEl: document.getElementById("tts-timer"),
  previewEl: document.getElementById("tts-speaker-preview"),
  clearBtn: document.getElementById("tts-clear-rec"),
});

/* ── File drop zones ──────────────────── */
function setupFileDrop(dropId, inputId, nameId) {
  const drop = document.getElementById(dropId);
  const input = document.getElementById(inputId);
  const nameEl = document.getElementById(nameId);

  const showFiles = () => {
    const files = [...input.files];
    nameEl.textContent =
      files.length > 1 ? t("files_selected", { n: files.length }) : files[0]?.name || "";
  };

  input.addEventListener("change", showFiles);
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("dragover");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      showFiles();
    }
  });
}

setupFileDrop("tts-file-drop", "tts-speaker-file", "tts-file-name");
setupFileDrop("stt-file-drop", "stt-file", "stt-file-name");
setupFileDrop("convert-file-drop", "convert-file", "convert-file-name");
setupFileDrop("ft-file-drop", "ft-files", "ft-file-name");

/* ── TTS form extras ──────────────────── */
const ttsText = document.getElementById("tts-text");
const ttsCharcount = document.getElementById("tts-charcount");
ttsText.addEventListener("input", () => {
  ttsCharcount.textContent = `${ttsText.value.length} / 5000`;
});

document.querySelectorAll(".quick-samples .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const lang = chip.dataset.sample;
    ttsText.value = t(lang === "tr" ? "sample_tr" : "sample_en");
    ttsText.dispatchEvent(new Event("input"));
    document.getElementById("tts-language").value = lang;
  });
});

const speedInput = document.getElementById("tts-speed");
const speedValue = document.getElementById("tts-speed-value");

const TTS_DEFAULTS = {
  speed: 1,
  pitch: 0,
  volume: 1,
  sentence_pause_ms: 0,
  split_sentences: true,
  trim_silence: false,
  normalize: false,
  fade: false,
  denoise: false,
  denoise_speaker: false,
  mp3_bitrate: 128,
  temperature: 0.75,
  top_p: 0.85,
  repetition_penalty: 10,
  top_k: 50,
  length_penalty: 1,
};

const ttsSliders = [
  { input: speedInput, valueEl: speedValue, format: (v) => `${v.toFixed(2).replace(/0$/, "")}×` },
  {
    input: document.getElementById("tts-pitch"),
    valueEl: document.getElementById("tts-pitch-value"),
    format: (v) => (v === 0 ? t("pitch_normal") : v > 0 ? `+${v}` : String(v)),
  },
  {
    input: document.getElementById("tts-volume"),
    valueEl: document.getElementById("tts-volume-value"),
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    input: document.getElementById("tts-sentence-pause"),
    valueEl: document.getElementById("tts-sentence-pause-value"),
    format: (v) => `${Math.round(v)} ms`,
  },
  { input: document.getElementById("tts-temperature"), valueEl: document.getElementById("tts-temperature-value"), format: (v) => v.toFixed(2) },
  { input: document.getElementById("tts-top-p"), valueEl: document.getElementById("tts-top-p-value"), format: (v) => v.toFixed(2) },
  { input: document.getElementById("tts-repetition-penalty"), valueEl: document.getElementById("tts-repetition-penalty-value"), format: (v) => v.toFixed(1) },
  { input: document.getElementById("tts-top-k"), valueEl: document.getElementById("tts-top-k-value"), format: (v) => String(Math.round(v)) },
  { input: document.getElementById("tts-length-penalty"), valueEl: document.getElementById("tts-length-penalty-value"), format: (v) => v.toFixed(2) },
];

for (const { input, valueEl, format } of ttsSliders) {
  input.addEventListener("input", () => {
    valueEl.textContent = format(parseFloat(input.value));
  });
}

document.getElementById("tts-reset-advanced").addEventListener("click", () => {
  speedInput.value = TTS_DEFAULTS.speed;
  document.getElementById("tts-pitch").value = TTS_DEFAULTS.pitch;
  document.getElementById("tts-volume").value = TTS_DEFAULTS.volume;
  document.getElementById("tts-sentence-pause").value = TTS_DEFAULTS.sentence_pause_ms;
  document.getElementById("tts-split-sentences").checked = TTS_DEFAULTS.split_sentences;
  document.getElementById("tts-trim-silence").checked = TTS_DEFAULTS.trim_silence;
  document.getElementById("tts-normalize").checked = TTS_DEFAULTS.normalize;
  document.getElementById("tts-fade").checked = TTS_DEFAULTS.fade;
  document.getElementById("tts-denoise").checked = TTS_DEFAULTS.denoise;
  document.getElementById("tts-denoise-speaker").checked = TTS_DEFAULTS.denoise_speaker;
  document.getElementById("tts-mp3-bitrate").value = TTS_DEFAULTS.mp3_bitrate;
  document.getElementById("tts-temperature").value = TTS_DEFAULTS.temperature;
  document.getElementById("tts-top-p").value = TTS_DEFAULTS.top_p;
  document.getElementById("tts-repetition-penalty").value = TTS_DEFAULTS.repetition_penalty;
  document.getElementById("tts-top-k").value = TTS_DEFAULTS.top_k;
  document.getElementById("tts-length-penalty").value = TTS_DEFAULTS.length_penalty;
  for (const { input, valueEl, format } of ttsSliders) {
    valueEl.textContent = format(parseFloat(input.value));
  }
});

const tempInput = document.getElementById("tts-temperature");
const ttsFormatSelect = document.getElementById("tts-format");
const ttsMp3BitrateWrap = document.getElementById("tts-mp3-bitrate-wrap");

function updateMp3BitrateVisibility() {
  ttsMp3BitrateWrap.classList.toggle("hidden", ttsFormatSelect.value !== "mp3");
}

ttsFormatSelect.addEventListener("change", updateMp3BitrateVisibility);
updateMp3BitrateVisibility();

const saveVoiceCheck = document.getElementById("tts-save-voice");
const saveVoiceName = document.getElementById("tts-save-voice-name");
saveVoiceCheck.addEventListener("change", () => {
  saveVoiceName.classList.toggle("hidden", !saveVoiceCheck.checked);
});

const presetNameInput = document.getElementById("tts-preset-name");
const presetStatus = document.getElementById("tts-preset-status");

function showPresetStatus(message, type = "success") {
  presetStatus.textContent = message;
  presetStatus.className = `preset-status${type === "error" ? " error" : ""}`;
  presetStatus.classList.remove("hidden");
  if (type === "success") {
    setTimeout(() => presetStatus.classList.add("hidden"), 4000);
  }
}

document.getElementById("tts-save-preset").addEventListener("click", async () => {
  const name = presetNameInput.value.trim();
  if (!name) {
    showPresetStatus(t("err_need_preset_name"), "error");
    return;
  }

  const btn = document.getElementById("tts-save-preset");
  btn.disabled = true;

  try {
    const settings = collectCurrentSettings();
    const fd = new FormData();
    fd.append("name", name);
    fd.append("settings", JSON.stringify(settings));

    if (selectedVoice.type === "custom") {
      const fileInput = document.getElementById("tts-speaker-file");
      const recorded = ttsRecorder.getBlob();
      if (fileInput.files.length > 0) {
        fd.append("file", fileInput.files[0]);
      } else if (recorded) {
        fd.append("file", recorded, "reference.wav");
      } else {
        throw new Error(t("err_no_audio"));
      }
    }

    const res = await fetch("/voices", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(parseError(res, err));
    }

    const saved = await res.json();
    presetNameInput.value = "";
    showPresetStatus(t("msg_preset_saved", { name: saved.name }));
    await loadSavedVoices();
    selectVoice({ type: "saved", id: saved.id });
    if (saved.settings) applyVoiceSettings(saved.settings);
  } catch (err) {
    showPresetStatus(err.message || t("err_tts"), "error");
  } finally {
    btn.disabled = false;
  }
});

/* ── TTS submit ───────────────────────── */
const ttsSubmit = document.getElementById("tts-submit");
const ttsCancel = document.getElementById("tts-cancel");
let ttsAbortController = null;

function setTtsGenerating(busy) {
  setBusy(ttsSubmit, busy);
  ttsCancel.classList.toggle("hidden", !busy);
}

ttsCancel.addEventListener("click", () => {
  ttsAbortController?.abort();
});

document.getElementById("tts-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = document.getElementById("tts-status");
  const result = document.getElementById("tts-result");
  const audio = document.getElementById("tts-audio");
  const download = document.getElementById("tts-download");

  hide(result);
  const device = engineDevice.toUpperCase();
  showStatus(
    status,
    engineReady ? t("msg_generating", { device }) : t("msg_loading_model", { device }),
    "loading"
  );
  ttsAbortController = new AbortController();
  setTtsGenerating(true);

  try {
    const fd = new FormData();
    fd.append("text", ttsText.value);
    fd.append("language", document.getElementById("tts-language").value);
    fd.append("format", document.getElementById("tts-format").value);

    const speed = parseFloat(speedInput.value);
    if (speed !== TTS_DEFAULTS.speed) fd.append("speed", speed);
    const pitch = parseInt(document.getElementById("tts-pitch").value, 10);
    if (pitch !== TTS_DEFAULTS.pitch) fd.append("pitch", pitch);
    const volume = parseFloat(document.getElementById("tts-volume").value);
    if (volume !== TTS_DEFAULTS.volume) fd.append("volume", volume);
    const sentencePause = parseInt(document.getElementById("tts-sentence-pause").value, 10);
    if (sentencePause !== TTS_DEFAULTS.sentence_pause_ms) fd.append("sentence_pause_ms", sentencePause);
    if (!document.getElementById("tts-split-sentences").checked) fd.append("split_sentences", "false");
    if (document.getElementById("tts-trim-silence").checked) fd.append("trim_silence", "true");
    if (document.getElementById("tts-normalize").checked) fd.append("normalize", "true");
    if (document.getElementById("tts-fade").checked) fd.append("fade_ms", 100);
    if (document.getElementById("tts-denoise").checked) fd.append("denoise", "true");
    if (document.getElementById("tts-denoise-speaker").checked) fd.append("denoise_speaker", "true");
    const mp3Bitrate = parseInt(document.getElementById("tts-mp3-bitrate").value, 10);
    if (ttsFormatSelect.value === "mp3" && mp3Bitrate !== TTS_DEFAULTS.mp3_bitrate) {
      fd.append("mp3_bitrate", mp3Bitrate);
    }
    const temp = parseFloat(tempInput.value);
    if (temp !== TTS_DEFAULTS.temperature) fd.append("temperature", temp);
    const topP = parseFloat(document.getElementById("tts-top-p").value);
    if (topP !== TTS_DEFAULTS.top_p) fd.append("top_p", topP);
    const repPenalty = parseFloat(document.getElementById("tts-repetition-penalty").value);
    if (repPenalty !== TTS_DEFAULTS.repetition_penalty) fd.append("repetition_penalty", repPenalty);
    const topK = parseInt(document.getElementById("tts-top-k").value, 10);
    if (topK !== TTS_DEFAULTS.top_k) fd.append("top_k", topK);
    const lengthPenalty = parseFloat(document.getElementById("tts-length-penalty").value);
    if (lengthPenalty !== TTS_DEFAULTS.length_penalty) fd.append("length_penalty", lengthPenalty);

    const finetuneId = document.getElementById("tts-finetune").value;
    if (finetuneId) fd.append("finetune_id", finetuneId);

    if (selectedVoice.type === "saved") {
      fd.append("saved_voice", selectedVoice.id);
    } else if (selectedVoice.type === "example") {
      fd.append("example_voice", selectedVoice.id);
    } else if (selectedVoice.type === "custom") {
      const fileInput = document.getElementById("tts-speaker-file");
      const recorded = ttsRecorder.getBlob();
      if (fileInput.files.length > 0) {
        fd.append("speaker", fileInput.files[0]);
      } else if (recorded) {
        fd.append("speaker", recorded, "reference.wav");
      } else {
        throw new Error(t("err_no_audio"));
      }
      if (saveVoiceCheck.checked) {
        const name = saveVoiceName.value.trim();
        if (!name) throw new Error(t("err_need_voice_name"));
        fd.append("save_voice_as", name);
      }
    }

    const started = performance.now();
    const res = await fetch("/tts/upload", {
      method: "POST",
      body: fd,
      signal: ttsAbortController.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(parseError(res, err));
    }

    const blob = await res.blob();
    const ext = blob.type.includes("mpeg") ? "mp3" : "wav";
    const url = URL.createObjectURL(blob);
    audio.src = url;
    download.href = url;
    download.download = `speech.${ext}`;

    const elapsed = ((performance.now() - started) / 1000).toFixed(1);
    audio.onloadedmetadata = () => {
      document.getElementById("tts-result-meta").textContent =
        `${audio.duration.toFixed(1)}s · ${ext.toUpperCase()} · ${elapsed}s`;
    };

    result.classList.remove("hidden");
    hide(status);

    if (saveVoiceCheck.checked) {
      saveVoiceCheck.checked = false;
      saveVoiceName.classList.add("hidden");
      saveVoiceName.value = "";
      await loadSavedVoices();
    }
  } catch (err) {
    if (err.name === "AbortError") {
      showStatus(status, t("msg_cancelled"), "success");
    } else {
      showStatus(status, err.message || t("err_tts"), "error");
    }
  } finally {
    ttsAbortController = null;
    setTtsGenerating(false);
    pollEngine();
  }
});

/* ── STT submit ───────────────────────── */
let lastTranscript = null;

document.getElementById("stt-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = document.getElementById("stt-status");
  const result = document.getElementById("stt-result");
  const submit = document.getElementById("stt-submit");

  hide(result);
  showStatus(status, t("msg_transcribing"), "loading");
  setBusy(submit, true);

  try {
    const fd = new FormData();
    const lang = document.getElementById("stt-language").value;
    if (lang) fd.append("language", lang === "zh-cn" ? "zh" : lang);

    const fileInput = document.getElementById("stt-file");
    if (fileInput.files.length > 0) {
      fd.append("file", fileInput.files[0]);
    } else {
      const recorded = sttRecorder.getBlob();
      if (!recorded) throw new Error(t("err_no_audio"));
      fd.append("file", recorded, "recording.wav");
    }

    if (document.getElementById("stt-denoise").checked) fd.append("denoise", "true");

    const res = await fetch("/stt", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(parseError(res, err));
    }

    const data = await res.json();
    lastTranscript = data;
    document.getElementById("stt-text").textContent = data.text;
    document.getElementById("stt-meta").textContent =
      `${t("meta_lang")}: ${langName(data.language)} (${(data.language_probability * 100).toFixed(0)}%) · ` +
      `${t("meta_duration")}: ${data.duration.toFixed(1)}s`;

    const segments = document.getElementById("stt-segments");
    segments.innerHTML = "";
    for (const seg of data.segments) {
      const li = document.createElement("li");
      const ts = document.createElement("span");
      ts.className = "ts";
      ts.textContent = `${formatTs(seg.start)} – ${formatTs(seg.end)}`;
      const text = document.createElement("span");
      text.textContent = seg.text;
      li.append(ts, text);
      segments.appendChild(li);
    }
    segments.classList.add("hidden");
    document.getElementById("stt-toggle-segments").textContent = t("btn_segments");

    result.classList.remove("hidden");
    hide(status);
  } catch (err) {
    showStatus(status, err.message || t("err_stt"), "error");
  } finally {
    setBusy(submit, false);
  }
});

document.getElementById("stt-copy").addEventListener("click", async (e) => {
  if (!lastTranscript) return;
  await navigator.clipboard.writeText(lastTranscript.text);
  const btn = e.currentTarget;
  btn.textContent = t("btn_copied");
  setTimeout(() => (btn.textContent = t("btn_copy")), 1500);
});

document.getElementById("stt-download-txt").addEventListener("click", () => {
  if (!lastTranscript) return;
  const blob = new Blob([lastTranscript.text], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "transcript.txt";
  a.click();
  URL.revokeObjectURL(a.href);
});

document.getElementById("stt-toggle-segments").addEventListener("click", (e) => {
  const segments = document.getElementById("stt-segments");
  const hidden = segments.classList.toggle("hidden");
  e.currentTarget.textContent = t(hidden ? "btn_segments" : "btn_segments_hide");
});

/* ── MP3 → WAV ────────────────────────── */
document.getElementById("convert-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = document.getElementById("convert-status");
  const result = document.getElementById("convert-result");
  const submit = document.getElementById("convert-submit");
  const fileInput = document.getElementById("convert-file");

  hide(result);
  showStatus(status, t("msg_converting"), "loading");
  setBusy(submit, true);

  try {
    if (!fileInput.files.length) throw new Error(t("err_no_mp3"));

    const fd = new FormData();
    fd.append("file", fileInput.files[0]);

    const sr = document.getElementById("convert-sample-rate").value;
    if (sr) fd.append("sample_rate", sr);

    const started = performance.now();
    const res = await fetch("/convert/mp3-to-wav", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(parseError(res, err));
    }

    const blob = await res.blob();
    const audio = document.getElementById("convert-audio");
    const download = document.getElementById("convert-download");
    const srcName = fileInput.files[0].name.replace(/\.mp3$/i, "") || "converted";
    const url = URL.createObjectURL(blob);

    audio.src = url;
    download.href = url;
    download.download = `${srcName}.wav`;

    const elapsed = ((performance.now() - started) / 1000).toFixed(1);
    audio.onloadedmetadata = () => {
      document.getElementById("convert-result-meta").textContent =
        `${audio.duration.toFixed(1)}s · WAV · ${elapsed}s`;
    };

    result.classList.remove("hidden");
    hide(status);
  } catch (err) {
    showStatus(status, err.message || t("err_convert"), "error");
  } finally {
    setBusy(submit, false);
  }
});

/* ── Fine-tune ────────────────────────── */
async function loadFinetuneModels() {
  const data = await fetch("/finetune/models").then((r) => r.json()).catch(() => ({ models: [] }));
  const select = document.getElementById("tts-finetune");
  const current = select.value;
  select.innerHTML = `<option value="">${t("opt_base")}</option>`;
  for (const model of data.models) {
    const opt = document.createElement("option");
    opt.value = model.id;
    opt.textContent = `${model.name} (${langName(model.language)})`;
    select.appendChild(opt);
  }
  if (current) select.value = current;
}

async function refreshFinetuneJobs() {
  const data = await fetch("/finetune/jobs").then((r) => r.json()).catch(() => ({ jobs: [] }));
  const list = document.getElementById("finetune-job-list");
  list.innerHTML = "";
  if (!data.jobs.length) {
    const li = document.createElement("li");
    li.textContent = t("no_jobs");
    li.style.color = "var(--text-faint)";
    list.appendChild(li);
    return;
  }
  for (const job of data.jobs) {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "job-name";
    name.textContent = job.name;
    const badge = document.createElement("span");
    badge.className = `job-badge ${job.status}`;
    badge.textContent = job.status;
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `${langName(job.language)} · ${job.id}`;
    li.append(name, badge, meta);
    if (job.message) {
      const msg = document.createElement("span");
      msg.className = "job-msg";
      msg.textContent = job.message;
      li.appendChild(msg);
    }
    list.appendChild(li);
  }
  await loadFinetuneModels();
}

let finetunePollId = null;

function startFinetunePolling() {
  if (finetunePollId) return;
  finetunePollId = setInterval(refreshFinetuneJobs, 5000);
}

document.getElementById("finetune-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  const status = document.getElementById("finetune-status");
  const submit = document.getElementById("finetune-submit");

  showStatus(status, t("msg_ft_starting"), "loading");
  setBusy(submit, true);

  try {
    const fd = new FormData(form);
    const res = await fetch("/finetune/jobs", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(parseError(res, err));
    }
    const job = await res.json();
    showStatus(status, t("msg_ft_started", { id: job.id }), "success");
    startFinetunePolling();
    await refreshFinetuneJobs();
  } catch (err) {
    showStatus(status, err.message || t("err_ft"), "error");
  } finally {
    setBusy(submit, false);
  }
});

/* ── UI language toggle ───────────────── */
document.getElementById("ui-lang-en").addEventListener("click", () => setUiLang("en"));
document.getElementById("ui-lang-tr").addEventListener("click", () => setUiLang("tr"));

document.addEventListener("ui-lang-changed", () => {
  fillLanguageSelect(document.getElementById("tts-language"));
  fillLanguageSelect(document.getElementById("ft-language"));
  fillLanguageSelect(document.getElementById("stt-language"), { autoOption: true });
  renderVoicePicker();
  refreshFinetuneJobs();
  pollEngine();
});

/* ── Init ─────────────────────────────── */
applyTranslations();
pollEngine();
loadLanguages();
loadSavedVoices();
loadExampleVoices();
refreshFinetuneJobs();
startFinetunePolling();
