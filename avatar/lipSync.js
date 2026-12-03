// Mouth level and vowel shape from an audio track. The analyser only listens: it is not connected to the
// speakers, so whatever already plays the track (LiveKit's <audio> element) is left alone.

const FLOOR = 0.012;  // RMS below this is silence / codec noise
const FULL = 0.2;     // RMS at which the mouth is fully open (AivisSpeech peaks around 0.2-0.25)

// Vowel from the spectrum: 12 MFCCs (24 mel bands, 100-5000 Hz, 1024-point Blackman FFT, the analyser's own),
// compared with each vowel's average. The averages were fitted on AivisSpeech コハク saying かかかか, きききき, …
// (10 consonants per vowel). On consonants held out of the fit it gets the vowel right ~40-50% of the time,
// but open (a/o) vs spread (i/e), which is what shows on the mouth, ~75-85%; u is the weak one.
// shortcut: fitted on one AivisSpeech voice; another voice (or ElevenLabs) may need refitting.
const CENTROIDS = {
  aa: [11.415, -6.884, -7.929, -1.832, -4.952, -2.339, -5.405, -4.84, -4.557, -3.982, -2.105, -0.579],
  ih: [7.498, 1.374, -8.181, -5.84, -4.69, -6.756, -5.22, -4.199, -4.658, -1.993, 1.89, 3.308],
  ou: [10.604, -3.693, -6.326, -5.038, -5.619, -2.829, -6.138, -4.778, -5.054, -2.518, 0.764, 1.677],
  ee: [7.689, -0.23, -5.881, -7.959, -2.568, -3.853, -5.856, -3.465, -5.659, -3.233, 0.016, 1.616],
  oh: [12.747, -7.547, -8.824, -2.15, -6.709, -2.908, -5.817, -4.814, -5.993, -3.048, -0.302, 2.029],
};
const VOWELS = Object.keys(CENTROIDS);
// softness of the blend: nearest and second-nearest vowel are typically ~30 apart in squared distance, so ~3:1
const TEMPERATURE = 30;
const N_MEL = 24, N_MFCC = 12;

function melFilters(binCount, sampleRate) {
  const mel = f => 1127 * Math.log(1 + f / 700), hz = m => 700 * (Math.exp(m / 1127) - 1);
  const lo = mel(100), hi = mel(5000);
  const pts = Array.from({ length: N_MEL + 2 }, (_, i) => hz(lo + (hi - lo) * i / (N_MEL + 1)));
  const binHz = sampleRate / 2 / binCount;
  return Array.from({ length: N_MEL }, (_, k) => Float32Array.from({ length: binCount }, (_, b) => {
    const f = b * binHz;
    return Math.max(0, Math.min((f - pts[k]) / (pts[k + 1] - pts[k]), (pts[k + 2] - f) / (pts[k + 2] - pts[k + 1])));
  }));
}

/** Returns { read(), close() }. read() gives { level, shape } once per frame: level is the mouth
 *  opening 0..1, shape the weight of each vowel mouth (aa, ih, ou, ee, oh), summing to 1. */
export function listenToTrack(mediaStreamTrack) {
  const ctx = new AudioContext();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;  // ~21 ms at 48 kHz
  analyser.smoothingTimeConstant = 0;  // the controller smooths; the analyser's own smoothing would blur vowels
  const source = ctx.createMediaStreamSource(new MediaStream([mediaStreamTrack]));
  source.connect(analyser);
  ctx.resume().catch(() => {});  // created after a click, but a context can still start suspended
  const samples = new Float32Array(analyser.fftSize);
  const spectrum = new Float32Array(analyser.frequencyBinCount);
  const filters = melFilters(analyser.frequencyBinCount, ctx.sampleRate);
  const logMel = new Float32Array(N_MEL);
  const mfcc = new Float32Array(N_MFCC);
  let shape = { aa: 1, ih: 0, ou: 0, ee: 0, oh: 0 };

  return {
    read() {
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (const s of samples) sum += s * s;
      const rms = Math.sqrt(sum / samples.length);
      const level = Math.min(1, Math.max(0, (rms - FLOOR) / (FULL - FLOOR)));
      if (level > 0) shape = vowelShape();  // in silence keep the last shape, the mouth is closing anyway
      return { level, shape };
    },
    close() {
      source.disconnect();
      ctx.close().catch(() => {});
    },
  };

  function vowelShape() {
    analyser.getFloatFrequencyData(spectrum);  // dB
    for (let k = 0; k < N_MEL; k++) {
      let e = 1e-30;
      const f = filters[k];
      for (let b = 0; b < spectrum.length; b++) if (f[b]) e += f[b] * 10 ** (spectrum[b] / 10);
      logMel[k] = Math.log10(e);
    }
    for (let c = 1; c <= N_MFCC; c++) {
      let m = 0;
      for (let k = 0; k < N_MEL; k++) m += Math.cos(Math.PI * c * (k + 0.5) / N_MEL) * logMel[k];
      mfcc[c - 1] = m;
    }
    const weights = {};
    let total = 0;
    for (const v of VOWELS) weights[v] = CENTROIDS[v].reduce((d, x, i) => d + (mfcc[i] - x) ** 2, 0);
    const best = Math.min(...Object.values(weights));
    for (const v of VOWELS) total += weights[v] = Math.exp(-(weights[v] - best) / TEMPERATURE);
    for (const v of VOWELS) weights[v] /= total;
    return weights;
  }
}
