class MicRecorder {
  constructor() {
    this.stream = null;
    this.mediaRecorder = null;
    this.chunks = [];
  }

  get isRecording() {
    return this.mediaRecorder?.state === "recording";
  }

  async start() {
    if (this.isRecording) return;

    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.chunks = [];
    this.mediaRecorder = new MediaRecorder(this.stream);
    this.mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.chunks.push(e.data);
    };
    this.mediaRecorder.start();
  }

  stop() {
    return new Promise((resolve, reject) => {
      if (!this.mediaRecorder || this.mediaRecorder.state === "inactive") {
        reject(new Error("Not recording"));
        return;
      }

      this.mediaRecorder.onstop = async () => {
        const mimeType = this.mediaRecorder?.mimeType || "audio/webm";
        this._cleanup();
        try {
          const blob = new Blob(this.chunks, { type: mimeType });
          resolve(await toWavBlob(blob));
        } catch (err) {
          reject(err);
        }
      };

      this.mediaRecorder.stop();
    });
  }

  cancel() {
    if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
      this.mediaRecorder.onstop = null;
      this.mediaRecorder.stop();
    }
    this._cleanup();
    this.chunks = [];
  }

  _cleanup() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.mediaRecorder = null;
  }
}

async function toWavBlob(blob) {
  const ctx = new AudioContext();
  try {
    const audioBuffer = await ctx.decodeAudioData(await blob.arrayBuffer());
    return encodeWav(mixToMono(audioBuffer), audioBuffer.sampleRate);
  } finally {
    await ctx.close();
  }
}

function mixToMono(audioBuffer) {
  if (audioBuffer.numberOfChannels === 1) {
    return audioBuffer.getChannelData(0);
  }
  const mono = new Float32Array(audioBuffer.length);
  for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
    const data = audioBuffer.getChannelData(ch);
    for (let i = 0; i < audioBuffer.length; i++) mono[i] += data[i];
  }
  const scale = 1 / audioBuffer.numberOfChannels;
  for (let i = 0; i < mono.length; i++) mono[i] *= scale;
  return mono;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

function formatDuration(ms) {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function setupRecorderUI({ recordBtn, stopBtn, timerEl, previewEl, clearBtn }) {
  const recorder = new MicRecorder();
  let blobUrl = null;
  let currentBlob = null;
  let timerId = null;
  let startedAt = null;

  function setPreview(blob) {
    currentBlob = blob || null;
    if (blobUrl) URL.revokeObjectURL(blobUrl);
    blobUrl = blob ? URL.createObjectURL(blob) : null;
    if (previewEl) {
      previewEl.src = blobUrl || "";
      previewEl.classList.toggle("hidden", !blob);
    }
    clearBtn?.classList.toggle("hidden", !blob);
  }

  recordBtn.addEventListener("click", async () => {
    try {
      await recorder.start();
      recordBtn.disabled = true;
      stopBtn.disabled = false;
      startedAt = Date.now();
      timerEl.textContent = "0:00";
      timerEl.classList.remove("hidden");
      timerId = setInterval(() => {
        timerEl.textContent = formatDuration(Date.now() - startedAt);
      }, 500);
    } catch (err) {
      alert(err.message || "Microphone access denied");
    }
  });

  stopBtn.addEventListener("click", async () => {
    stopBtn.disabled = true;
    clearInterval(timerId);
    try {
      setPreview(await recorder.stop());
    } catch (err) {
      alert(err.message || "Recording failed");
    } finally {
      recordBtn.disabled = false;
    }
  });

  clearBtn?.addEventListener("click", () => {
    setPreview(null);
    timerEl.classList.add("hidden");
    recordBtn.disabled = false;
    stopBtn.disabled = true;
  });

  return { getBlob: () => currentBlob };
}
