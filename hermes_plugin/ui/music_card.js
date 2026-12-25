/**
 * Hermes Desktop tool-media renderer for Melos Music Cards (FR-11).
 *
 * Self-contained ES module with zero third-party runtime dependencies:
 * - Clickable waveform seek bar
 * - Play/Pause and Loop controls
 * - Synced Whisper lyrics (lines.json / lines.words.json) with Lyrics toggle
 *   automatically hidden for instrumental tracks
 * - Local ffmpeg export (MP3, WAV, OGG, FLAC) via Hermes Desktop host bridge
 * - Reveal in file manager via Hermes Desktop host bridge
 */

export const EXPORT_FORMATS = ["mp3", "wav", "ogg", "flac"];

export function findActiveLyricIndex(lines, currentTimeS) {
  if (!Array.isArray(lines) || lines.length === 0) return -1;
  for (let i = 0; i < lines.length; i += 1) {
    const start = Number(lines[i].start ?? lines[i].start_s ?? 0);
    const end = Number(lines[i].end ?? lines[i].end_s ?? start + 4);
    if (currentTimeS >= start && currentTimeS <= end) return i;
  }
  return -1;
}

export function renderMusicCard(container, payload, hostBridge = {}) {
  const card = document.createElement("div");
  card.className = "melos-music-card";

  const header = document.createElement("div");
  header.className = "melos-card-header";
  const badgeClass = payload.qa_status === "pass" ? "melos-badge-pass" : "melos-badge-fail";
  header.innerHTML = `
    <div>
      <strong class="melos-title"></strong>
      <span class="melos-meta"></span>
    </div>
    <span class="melos-badge ${badgeClass}"></span>
  `;
  header.querySelector(".melos-title").textContent = payload.title || "Untitled Render";
  header.querySelector(".melos-meta").textContent = [
    payload.version,
    payload.mode,
    payload.bpm ? `${payload.bpm} BPM` : null,
    payload.keyscale,
    payload.seed != null ? `seed ${payload.seed}` : null,
  ].filter(Boolean).join(" · ");
  header.querySelector(".melos-badge").textContent = `QA: ${payload.qa_status || "unknown"}`;
  card.appendChild(header);

  const audio = document.createElement("audio");
  audio.src = payload.audio_url || payload.audio_path || "";
  audio.preload = "metadata";

  // Clickable waveform seek bar
  const wave = document.createElement("div");
  wave.className = "melos-waveform";
  wave.setAttribute("role", "slider");
  wave.setAttribute("aria-label", "Seek audio");
  const progress = document.createElement("div");
  progress.className = "melos-waveform-progress";
  wave.appendChild(progress);
  wave.addEventListener("click", (ev) => {
    const rect = wave.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(rect.width, 1)));
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      audio.currentTime = frac * audio.duration;
    }
  });
  card.appendChild(wave);

  // Transport controls: Play/Pause, Loop, Lyrics toggle, Export, Reveal
  const controls = document.createElement("div");
  controls.className = "melos-controls";

  const playBtn = document.createElement("button");
  playBtn.textContent = "Play";
  playBtn.addEventListener("click", () => {
    if (audio.paused) {
      audio.play();
      playBtn.textContent = "Pause";
    } else {
      audio.pause();
      playBtn.textContent = "Play";
    }
  });
  controls.appendChild(playBtn);

  const loopBtn = document.createElement("button");
  loopBtn.textContent = "Loop: Off";
  loopBtn.addEventListener("click", () => {
    audio.loop = !audio.loop;
    loopBtn.textContent = audio.loop ? "Loop: On" : "Loop: Off";
  });
  controls.appendChild(loopBtn);

  // Synced Whisper lyrics (hidden for instrumental tracks)
  let lyricsBox = null;
  const lyricsLines = Array.isArray(payload.lyrics_lines) ? payload.lyrics_lines : [];
  if (!payload.instrumental && (lyricsLines.length > 0 || payload.lyrics_sidecar)) {
    const lyrBtn = document.createElement("button");
    lyrBtn.textContent = "Lyrics";
    lyricsBox = document.createElement("div");
    lyricsBox.className = "melos-lyrics melos-hidden";
    lyricsLines.forEach((ln) => {
      const p = document.createElement("p");
      p.textContent = ln.text || ln.word || "";
      lyricsBox.appendChild(p);
    });
    lyrBtn.addEventListener("click", () => lyricsBox.classList.toggle("melos-hidden"));
    controls.appendChild(lyrBtn);
  }

  // Local ffmpeg export selector
  const exportSel = document.createElement("select");
  exportSel.setAttribute("aria-label", "Export format");
  EXPORT_FORMATS.forEach((fmt) => {
    const opt = document.createElement("option");
    opt.value = fmt;
    opt.textContent = `Export ${fmt.toUpperCase()}`;
    exportSel.appendChild(opt);
  });
  const exportBtn = document.createElement("button");
  exportBtn.textContent = "Export";
  exportBtn.addEventListener("click", () => {
    if (typeof hostBridge.exportAudio === "function") {
      hostBridge.exportAudio({ path: payload.audio_path, format: exportSel.value });
    }
  });
  controls.appendChild(exportSel);
  controls.appendChild(exportBtn);

  // Reveal in file manager
  const revealBtn = document.createElement("button");
  revealBtn.textContent = "Reveal";
  revealBtn.addEventListener("click", () => {
    if (typeof hostBridge.revealInFileManager === "function") {
      hostBridge.revealInFileManager(payload.audio_path);
    }
  });
  controls.appendChild(revealBtn);

  card.appendChild(controls);
  if (lyricsBox) card.appendChild(lyricsBox);

  audio.addEventListener("timeupdate", () => {
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      progress.style.width = `${(audio.currentTime / audio.duration) * 100}%`;
    }
    if (lyricsBox && lyricsLines.length > 0) {
      const activeIdx = findActiveLyricIndex(lyricsLines, audio.currentTime);
      Array.from(lyricsBox.children).forEach((el, idx) => {
        el.classList.toggle("melos-lyric-active", idx === activeIdx);
      });
    }
  });

  container.appendChild(card);
  return { card, audio };
}
