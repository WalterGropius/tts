# Expressive TTS

Expressive text-to-speech that runs on CPU, fast enough for live conversation,
deployable to Vercel as a Python function.

Built to replace a hosted realtime voice API: your app keeps its own LLM and
chat logic, and this service does the talking. Push text deltas in over a
WebSocket as the model writes them; audio comes back before the sentence is
finished.

```
first audio        ~440 ms
realtime factor    0.22  (4.4x faster than playback, 4 cores)
model              Kokoro-82M, fp32 ONNX, 326 MB
cold start         ~1.0 s to load + ~0.4 s first inference
```

- **Emotion** — 18 presets (`warm`, `excited`, `sad`, `whisper`, `empathetic`,
  `nervous`, …), scalable in intensity and mixable per span.
- **Non-verbal cues** — `[laugh]`, `[sigh]`, `[breath]`, `[gasp]`, `[hmm]`,
  `[yawn]`, `[cough]` and 19 more, rendered *in the speaking voice*.
- **Automatic breathing** — inhales placed at natural phrase boundaries,
  scaled to the emotion and the length of the upcoming phrase.
- **Streaming** — HTTP chunked or WebSocket, PCM / WAV / MP3.
- **54 voices**, 8 languages, no GPU, no per-character billing.


> **Two engines.** The default is CPU (Kokoro, RTF 0.22) — fast, but its
> expressivity has a ceiling. For genuinely expressive speech (real laughs,
> sighs, emotional range) point it at a GPU worker running Orpheus or CSM:
> see **[docs/GPU_BACKEND.md](docs/GPU_BACKEND.md)**. Same API, same markup,
> same client — only the engine changes.

---

## Why this design

The obvious candidates for "expressive TTS" — Bark, Fish Speech, Chatterbox,
Parler — are autoregressive models in the billions of parameters. They produce
wonderful paralinguistics and they are hopeless for live CPU chat: many times
slower than realtime before you even reach a serverless memory limit.

Kokoro-82M is the opposite: non-autoregressive, 82M parameters, ~4.5x realtime
on four cores — but trained on clean, evenly-read speech, so out of the box it
is emotionally flat and cannot laugh or breathe.

So the model supplies the voice, and a layer on top supplies the performance.

### Emotion is applied to the style vector, not the audio

Kokoro is a StyleTTS2 derivative. Each voice is a `(510, 1, 256)` tensor — one
256-dim style vector per phoneme-token count. That vector splits into two
functionally distinct halves, which is verifiable by swapping each half between
two voices and measuring the output:

| swap | duration |
|---|---|
| baseline | 2.950 s |
| dims `0:128` replaced | 2.950 s (unchanged) |
| dims `128:256` replaced | 3.375 s (changed) |

Dims `0:128` drive the decoder (timbre, speaker identity); dims `128:256` drive
the duration/F0/energy predictor. So we can restyle *how* a line is delivered
while leaving *who* is speaking untouched: freeze the first half, modulate the
second.

Scaling the prosodic half's deviation from that voice's own mean gives a clean
arousal axis — F0 variance rises and pace quickens while median pitch stays put:

| prosody gain | duration | F0 median | F0 σ |
|---|---|---|---|
| 0.5 | 3.17 s | 198 Hz | 32.7 |
| 1.0 | 2.95 s | 197 Hz | 29.7 |
| 1.6 | 2.67 s | 197 Hz | 34.8 |
| 2.0 | 2.55 s | 188 Hz | 39.0 |

Everything the model cannot express natively — absolute pitch, breathiness,
brightness, tremor, pause length — is applied afterwards in `dsp.py`.

### Laughs come from the model, breaths do not

Voiced cues are synthesised by Kokoro from hand-written phoneme strings, so they
carry the caller's chosen voice. `hˈɐ hˈɐ hˈɐ` yields the three-pulse amplitude
envelope of a real laugh; `mˈmː` concentrates its energy below 1.5 kHz like a
genuine hum. A sampled laugh would belong to a different person than the one
talking.

Breaths are different. Asking the model for `hːːː` returns a fully *voiced*
vowel with a visible harmonic stack, because every phoneme it knows is speech.
Real breath is turbulent noise, so `dsp.synth_breath` generates it directly:
bandpassed noise with a vocal-tract resonance and an asymmetric envelope.

### Pitch shifting is free

Naively, shifting pitch at constant duration costs a WSOLA time-stretch —
~100 ms per chunk, and it smears transients. Instead the model's own `speed`
input pre-compensates: to raise pitch by ratio *r*, generate at `speed / r`
(longer), then resample by *r* (back to the original length, pitch up). One
polyphase filter, and the model predicts genuine durations rather than us
splicing frames.

### fp32 beats quantisation

Measured on 4 cores, same input:

| weights | size | load | RTF |
|---|---|---|---|
| **`model.onnx` (fp32)** | **326 MB** | **1.1 s** | **0.21** |
| `model_fp16.onnx` | 163 MB | 6.2 s | 0.21 |
| `model_quantized.onnx` (int8) | 92 MB | 0.9 s | **1.13** |
| `model_q8f16.onnx` (int8) | 86 MB | — | segfaults |

The int8 export runs **slower than realtime** — dequantisation overhead
dominates on this architecture — and fp16 pays a large one-off casting cost at
load. The usual "quantise for CPU" instinct is wrong here. Bundle size is not
the constraint; Vercel allows up to 5 GB.

---

## Deploy to Vercel

```bash
vercel deploy
```

`vercel.json` runs `scripts/fetch_models.py` at build time so weights ship
inside the bundle. Without that, every new instance downloads 326 MB before it
can answer its first request.

Because the bundle exceeds the default 250 MB limit, set this on the project
(Settings → Environment Variables) before deploying:

```
VERCEL_SUPPORT_LARGE_FUNCTIONS = 1
```

Weight resolution falls back gracefully, so a deploy still works if the build
step could not fetch them:

```
TTS_MODEL_PATH env  ->  bundled ./models  ->  /tmp cache  ->  Hugging Face
```

### Configuration

| variable | default | purpose |
|---|---|---|
| `TTS_API_KEYS` | *(none)* | Comma-separated bearer tokens. Unset = open. |
| `TTS_ALLOWED_ORIGINS` | `*` | CORS allowlist. |
| `TTS_DEFAULT_VOICE` | `af_heart` | |
| `TTS_DEFAULT_EMOTION` | `neutral` | |
| `TTS_THREADS` | `min(4, cores)` | ORT intra-op threads. |
| `TTS_AUTO_BREATH` | `true` | Automatic breath insertion. |
| `TTS_MAX_CHARS` | `8000` | Per-request limit. |
| `TTS_WARM_ON_BOOT` | `true` | Pre-build caches at startup. |
| `TTS_G2P_BACKEND` | `auto` | `auto` \| `misaki` \| `espeak`. |
| `TTS_MODEL_VARIANT` | `model` | Leave as fp32 unless benchmarking. |
| `TTS_BACKEND` | `auto` | `kokoro` \| `remote` \| `auto`. See [GPU backend](docs/GPU_BACKEND.md). |
| `TTS_REMOTE_URL` | *(none)* | Modal worker URL; enables the expressive engine. |
| `TTS_REMOTE_MODEL` | `orpheus` | `orpheus` \| `csm`. |
| `TTS_REMOTE_FALLBACK` | `1` | Degrade to CPU when the worker fails. |

Keep instances warm with a cron hitting `/health`, or Vercel's Fluid Compute.

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_models.py
uvicorn app.main:app --reload
```

Then open <http://localhost:8000> for a demo page with live streaming, or
<http://localhost:8000/docs> for the OpenAPI schema.

---

## Markup

Text is a script, not a string.

| syntax | meaning |
|---|---|
| `[laugh]` `[sigh]` `[breath]` `[gasp]` `[hmm]` | non-verbal cue |
| `[laugh:0.5]` | cue at half intensity |
| `[pause:400ms]` `[pause:1.5s]` | explicit silence |
| `<excited>…</excited>` | emotion span |
| `<sad:0.6>…</sad>` | emotion span at 60% intensity |
| `(sad) … (/sad)` | same thing, friendlier for LLM output |
| `**word**` / `~word~` | emphasis / de-emphasis |

```
[breath] Okay, so — <excited>it actually worked!</excited> [laugh]
I honestly did not expect that. [pause:500ms] Let me show you.
```

Unknown tags are spoken as literal text rather than silently dropped, so a
stray `[TODO]` is audible instead of invisible.

**Cues** — `laugh` `chuckle` `giggle` `snort` `sigh` `groan` `yawn` `breath`
`inhale` `exhale` `sharp_breath` `gasp` `oh` `ah` `ooh` `wow` `hmm` `mhm` `uh`
`um` `er` `tsk` `cough` `clear_throat` `sniff` `sob`, plus plural aliases
(`[laughs]`, `[sighs]`).

**Emotions** — `neutral` `warm` `happy` `excited` `sad` `tender` `calm`
`serious` `angry` `whisper` `playful` `curious` `empathetic` `confident`
`nervous` `tired` `awe` `narrator`, plus aliases (`cheerful`, `friendly`,
`anxious`, `sleepy`, …). `GET /v1/emotions` returns the full catalogue.

---

## API

### `POST /v1/speech`

```bash
curl -X POST https://your-app.vercel.app/v1/speech \
  -H 'Content-Type: application/json' \
  -d '{"text":"[breath] Hey! <happy>It worked.</happy> [laugh]",
       "voice":"af_heart","emotion":"warm"}' \
  --output speech.wav
```

| field | default | notes |
|---|---|---|
| `text` | required | with markup |
| `voice` | `af_heart` | see `/v1/voices` |
| `emotion` | `neutral` | see `/v1/emotions` |
| `intensity` | `1.0` | 0–2; 0 is neutral, >1 exaggerates |
| `speed` | `1.0` | 0.5–2 |
| `pitch` | `0.0` | semitones, −6 to 6 |
| `format` | `wav` | `wav` \| `pcm` \| `mp3` |
| `auto_breath` | `true` | |
| `seed` | *(stable)* | fixes breath placement |

Timing is returned in `X-Audio-Duration`, `X-Generate-Seconds` and
`X-Realtime-Factor`.

### `POST /v1/speech/stream`

Same body; audio is emitted as each unit renders. Use `format: "pcm"` for the
lowest latency — signed 16-bit little-endian mono at 24 kHz, no container.

### `WS /v1/realtime`

The endpoint for live chat. Send LLM text deltas as they arrive; each completed
sentence is spoken immediately.

```jsonc
{"type": "configure", "voice": "af_heart", "emotion": "warm"}
{"type": "append",    "text": "partial text from your model"}
{"type": "flush"}                     // speak whatever is buffered
{"type": "speak",     "text": "..."}  // one-shot, skips the buffer
{"type": "cancel"}                    // barge-in
```

The server replies with a JSON frame describing each chunk, followed by the
binary PCM frame it describes — so captions stay aligned without decoding audio.

### Other

`GET /health` · `GET /v1/voices` · `GET /v1/emotions` · `GET /docs`

---

## Client

```bash
npm install ./clients/typescript
```

```ts
import { RealtimeSession } from '@expressive-tts/client';

const voice = new RealtimeSession('wss://your-app.vercel.app/v1/realtime', {
  voice: 'af_heart',
  emotion: 'warm',
  onChunk: (m) => console.log(m.text),
});
await voice.connect();

for await (const delta of llmStream) voice.append(delta);
voice.flush();
```

`RealtimeSession` schedules each PCM frame on the Web Audio clock at the point
the previous one ends, so irregular arrival is inaudible. `cancel()` handles
barge-in.

For one-shot use:

```ts
import { ExpressiveTTS } from '@expressive-tts/client';

const tts = new ExpressiveTTS({ baseUrl: 'https://your-app.vercel.app' });
await tts.play('[breath] Hello there. <happy>Good to see you.</happy>');
```

---

## Guidance for the LLM

To get expressive output, let the model write the markup. Something like:

> You are speaking aloud, not writing. Use `[breath]`, `[laugh]`, `[sigh]`,
> `[hmm]` and `[pause:400ms]` where a person naturally would, and wrap shifts
> in feeling in `<excited>…</excited>`, `<sad>…</sad>`, `<warm>…</warm>`.
> Use them sparingly — at most one or two per reply.

Sparingly matters. Constant laughing reads as unhinged rather than warm.

---

## Development

```bash
pytest                    # 165 tests
pytest -m "not model"     # unit only, no weights needed
python scripts/benchmark.py --samples out/
```

`tests/` covers markup parsing, sentence/token chunking, DSP properties (a
synthesised breath is asserted to be *unvoiced*, via spectral peak-to-mean),
emotion algebra (the timbre half of the style vector must survive any emotion),
and the full HTTP + WebSocket surface.

### Layout

```
app/main.py              FastAPI: REST, streaming, WebSocket
expressive_tts/
  engine.py              ONNX session, voice packs, layered weight resolution
  g2p.py                 misaki -> espeak phonemiser chain
  markup.py              inline cue / emotion / pause parser
  emotions.py            presets + style-vector modulation
  nonverbals.py          cue phoneme recipes
  dsp.py                 pitch, tilt, breathiness, breath synthesis
  chunker.py             sentence splitting, token budget, flush points
  pipeline.py            orchestration and streaming
expressive_tts/backends/ engine abstraction: kokoro, remote GPU, fallback
worker/modal_app.py      Modal GPU worker (Orpheus / CSM)
scripts/                 fetch_models.py, benchmark.py
clients/typescript/      client SDK
public/index.html        demo page
```

## Licence

MIT. Kokoro-82M is Apache-2.0; misaki is MIT.
