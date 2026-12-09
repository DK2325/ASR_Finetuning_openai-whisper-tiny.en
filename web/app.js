/* =========================================================
   VoiceScribe front end
   Records mic audio in the browser, encodes 16 kHz mono WAV and
   POSTs it to server.py (same origin). Uploaded files are sent as-is.
   ========================================================= */

const $ = (id) => document.getElementById(id);
const els = {
    body: document.body,
    mic: $('mic'),
    hint: $('hint'),
    statusText: $('statusText'),
    transcript: $('transcript'),
    placeholder: $('placeholder'),
    final: $('final'),
    wordcount: $('wordcount'),
    copyBtn: $('copyBtn'),
    clearBtn: $('clearBtn'),
    unsupported: $('unsupported'),
    fileInput: $('fileInput'),
    uploadBtn: $('uploadBtn'),
    uploadName: $('uploadName'),
    uploadClear: $('uploadClear'),
    modelName: $('modelName'),
    results: $('results'),
};

let finalText = '';
let uploadBaseText = '';   // transcript before the current upload (for the × button)
let recording = false;
let busy = false;

// audio capture state
let audioCtx = null, mediaStream = null, sourceNode = null, processorNode = null;
let pcmChunks = [];
let captureRate = 16000;

/* ---------- view helpers ---------- */
function updateView() {
    els.transcript.classList.toggle('has-text', !!finalText.trim());
    els.final.textContent = finalText;
    const words = (finalText.trim().match(/\S+/g) || []).length;
    els.wordcount.textContent = `${words} ${words === 1 ? 'word' : 'words'}`;
    els.transcript.scrollTop = els.transcript.scrollHeight;
}

function flash(message, ms = 2600) {
    els.statusText.textContent = message;
    els.body.classList.add('message');
    setTimeout(() => {
        els.body.classList.remove('message');
        els.statusText.textContent = '';
    }, ms);
}

if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.unsupported.hidden = false;
    els.mic.disabled = true;
}

/* ---------- WAV encoding ---------- */
// Average-pool a Float32 PCM buffer down to 16 kHz.
function downsample(buffer, inRate, outRate) {
    if (outRate === inRate) return buffer;
    const ratio = inRate / outRate;
    const out = new Float32Array(Math.round(buffer.length / ratio));
    let inIdx = 0;
    for (let i = 0; i < out.length; i++) {
        const end = Math.round((i + 1) * ratio);
        let sum = 0, n = 0;
        for (; inIdx < end && inIdx < buffer.length; inIdx++) { sum += buffer[inIdx]; n++; }
        out[i] = n ? sum / n : 0;
    }
    return out;
}

// Float32 PCM (16 kHz mono) -> 16-bit PCM WAV Blob.
function encodeWav(samples, sampleRate) {
    const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
    const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    str(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE');
    str(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    str(36, 'data'); view.setUint32(40, samples.length * 2, true);
    for (let i = 0, off = 44; i < samples.length; i++, off += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: 'audio/wav' });
}

/* ---------- recording ---------- */
async function start() {
    if (recording || busy) return;
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (_) {
        flash('Microphone blocked: allow access and try again');
        return;
    }
    recording = true;
    pcmChunks = [];
    els.body.classList.add('listening');
    els.hint.style.opacity = 0;
    els.mic.setAttribute('aria-label', 'Stop listening');

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    captureRate = audioCtx.sampleRate;
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
    processorNode.onaudioprocess = (e) => {
        pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));  // buffer is reused: copy it
    };
    sourceNode.connect(processorNode);
    processorNode.connect(audioCtx.destination);
}

async function stop() {
    if (!recording) return;
    recording = false;
    els.body.classList.remove('listening');
    els.hint.style.opacity = 1;
    els.mic.setAttribute('aria-label', 'Start listening');

    try { processorNode.disconnect(); } catch (_) {}
    try { sourceNode.disconnect(); } catch (_) {}
    try { mediaStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { await audioCtx.close(); } catch (_) {}

    const total = pcmChunks.reduce((n, c) => n + c.length, 0);
    if (total === 0) return;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of pcmChunks) { merged.set(c, off); off += c.length; }
    pcmChunks = [];
    await sendToServer(encodeWav(downsample(merged, captureRate, 16000), 16000), 'recording.wav');
}

/* ---------- backend ---------- */
async function sendToServer(blob, filename) {
    busy = true;
    els.body.classList.add('processing');
    els.placeholder.textContent = 'Transcribing…';
    try {
        const form = new FormData();
        form.append('file', blob, filename);
        const res = await fetch('/transcribe', { method: 'POST', body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`);
        const text = (data.text || '').trim();
        if (text) finalText += (finalText && !/\s$/.test(finalText) ? ' ' : '') + text;
        else flash('No speech detected');
        updateView();
    } catch (err) {
        flash(err instanceof TypeError ? 'Server not reachable: is server.py running?' : err.message, 3500);
    } finally {
        busy = false;
        els.body.classList.remove('processing');
        els.placeholder.textContent = 'Your transcription will appear here…';
    }
}

/* ---------- uploads ---------- */
const AUDIO_RE = /audio|\.(mp3|wav|flac|ogg)$/i;

async function handleFile(file) {
    if (recording || busy) return;
    if (!AUDIO_RE.test(file.type + ' ' + file.name)) {
        flash('Please choose an audio file (WAV, FLAC, OGG or MP3)');
        return;
    }
    uploadBaseText = finalText;
    els.uploadName.textContent = file.name;
    els.uploadClear.hidden = false;
    els.uploadBtn.classList.add('busy');
    await sendToServer(file, file.name);
    els.uploadBtn.classList.remove('busy');
}

els.mic.addEventListener('click', () => (recording ? stop() : start()));
els.uploadBtn.addEventListener('click', () => { if (!recording && !busy) els.fileInput.click(); });
els.fileInput.addEventListener('change', async () => {
    const file = els.fileInput.files[0];
    if (file) await handleFile(file);
    els.fileInput.value = '';  // allow picking the same file again
});
els.uploadClear.addEventListener('click', () => {
    finalText = uploadBaseText;  // drop this file's text, keep earlier text
    els.uploadName.textContent = '';
    els.uploadClear.hidden = true;
    updateView();
});

const dropZone = document.querySelector('.transcript-wrap');
['dragenter', 'dragover'].forEach((ev) => dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!recording && !busy) dropZone.classList.add('dragover');
}));
['dragleave', 'dragend'].forEach((ev) => dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    if (ev === 'dragleave' && dropZone.contains(e.relatedTarget)) return;
    dropZone.classList.remove('dragover');
}));
dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) await handleFile(e.dataTransfer.files[0]);
});
// stop the browser from opening files dropped elsewhere on the page
['dragover', 'drop'].forEach((ev) => window.addEventListener(ev, (e) => {
    if (!dropZone.contains(e.target)) e.preventDefault();
}));

/* ---------- toolbar ---------- */
els.copyBtn.addEventListener('click', async () => {
    if (!finalText.trim()) return;
    try {
        await navigator.clipboard.writeText(finalText.trim());
        els.copyBtn.classList.add('copied');
        els.copyBtn.textContent = '✓ Copied';
        setTimeout(() => { els.copyBtn.classList.remove('copied'); els.copyBtn.textContent = '⧉ Copy'; }, 1400);
    } catch (_) {}
});
els.clearBtn.addEventListener('click', () => {
    finalText = '';
    uploadBaseText = '';
    els.uploadName.textContent = '';
    els.uploadClear.hidden = true;
    updateView();
});

// Space toggles recording when focus is not in a form control
document.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && e.target === document.body) {
        e.preventDefault();
        recording ? stop() : start();
    }
});

/* ---------- model info + evaluation results ---------- */
async function loadInfo() {
    let info;
    try {
        info = await (await fetch('/info')).json();
    } catch (_) {
        return;
    }
    els.modelName.textContent = `Serving: ${info.model}${info.fine_tuned ? '' : ' (original model, not fine-tuned)'}`;

    const r = info.results;
    if (!r || !r.models.base || !r.models.final) return;
    const rows = Object.values(r.sets)
        .filter((s) => !s.error && s.wer.base != null && s.wer.final != null)
        .map((s) => {
            const rel = ((s.wer.final - s.wer.base) / s.wer.base) * 100;
            const cls = rel < 0 ? 'better' : rel > 0 ? 'worse' : '';
            return `<tr><td>${s.description}</td><td>${(100 * s.wer.base).toFixed(2)}%</td>
                    <td>${(100 * s.wer.final).toFixed(2)}%</td><td class="${cls}">${rel > 0 ? '+' : ''}${rel.toFixed(1)}%</td></tr>`;
        });
    if (!rows.length) return;
    els.results.innerHTML = `
        <table>
            <thead><tr><th>Test set</th><th>Original</th><th>Fine-tuned</th><th>Change</th></tr></thead>
            <tbody>${rows.join('')}</tbody>
        </table>
        <p class="note">Word error rate on normalised text: lower is better.</p>`;
}

updateView();
loadInfo();
