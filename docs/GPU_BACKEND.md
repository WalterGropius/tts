# Expressive GPU backend

The CPU engine is fast (RTF 0.22) but its expressivity has a hard ceiling:
Kokoro was trained on clean, evenly-read speech, so laughs, sighs and genuine
emotional range are approximated by a layer on top rather than produced by the
model. This document sets up the alternative — an autoregressive speech LM on a
GPU — behind the same API.

Your app does not change. Same endpoints, same markup, same WebSocket protocol,
same client SDK.

## Why a GPU is not optional

Measured on 4 CPU cores: **8.0 sequential forward passes/sec for a 1.1B model.**

CSM-1B needs, per second of audio, 12.5 backbone passes plus 387 decoder passes
(32 codebooks × 12.5 frames/s), every one depending on the last:

| | needed/sec | % of a 4-core budget |
|---|---|---|
| backbone (1B) | 12.5 | 157% |
| decoder (100M) | 387 | 442% |

**Estimated CSM-1B on Vercel CPU: RTF ~6** — a ten-second reply takes about a
minute. Sesame's own streaming implementation is CUDA-only and reports RTF 0.28
on a 4090.

This is a serial-dependency problem, not an arithmetic one, so quantisation
does not fix it. Kokoro emits an entire waveform in **one** forward pass; CSM
emits ~400 sequential passes per audio-second. That ~400× gap is the whole
story.

## Choosing a model

| | licence | tags | notes |
|---|---|---|---|
| **Orpheus-3B** *(default)* | Apache-2.0, ungated | `<laugh>` `<chuckle>` `<sigh>` `<groan>` `<yawn>` `<gasp>` `<cough>` `<sniffle>` | Our markup maps straight onto these |
| **CSM-1B** | gated on HF | none | Conversational; expressivity comes from context, not tags |
| ~~Fish OpenAudio S1-mini~~ | **CC-BY-NC-SA — non-commercial only** | 50+ markers | Richest emotion vocabulary of the three, but the licence rules it out for a commercial app. Fish's commercial path is their proprietary 4B cloud API |

Orpheus is the default because it needs no licence acceptance and because its
tag vocabulary is what makes the expressive markup mean anything. CSM has the
better conversational feel but no way to ask it for a laugh.

## Deploy the worker

```bash
pip install modal
modal setup
```

Create the secret. `WORKER_TOKEN` authenticates callers; `HF_TOKEN` is only
needed for CSM, which is gated:

```bash
modal secret create expressive-tts-secrets \
  WORKER_TOKEN="$(openssl rand -hex 32)" \
  HF_TOKEN="hf_..."          # only for CSM
```

Populate the weights volume once, so cold starts do not re-download gigabytes:

```bash
modal run worker/modal_app.py::download_weights --model orpheus
```

For CSM you must first accept the terms at
<https://huggingface.co/sesame/csm-1b> with the account owning `HF_TOKEN`,
otherwise the download fails with a gated-repo error.

Deploy:

```bash
modal deploy worker/modal_app.py
```

Modal prints a URL like `https://<you>--expressive-tts-web.modal.run`.

## Point Vercel at it

Set on the Vercel project:

```
TTS_BACKEND=auto
TTS_REMOTE_URL=https://<you>--expressive-tts-web.modal.run
TTS_REMOTE_TOKEN=<the WORKER_TOKEN value>
TTS_REMOTE_MODEL=orpheus
```

| variable | default | meaning |
|---|---|---|
| `TTS_BACKEND` | `auto` | `kokoro` \| `remote` \| `auto` (remote when a URL is set) |
| `TTS_REMOTE_URL` | — | Modal worker URL |
| `TTS_REMOTE_TOKEN` | — | must match `WORKER_TOKEN` |
| `TTS_REMOTE_MODEL` | `orpheus` | `orpheus` \| `csm` |
| `TTS_REMOTE_FALLBACK` | `1` | fall back to CPU when the worker fails |
| `TTS_REMOTE_TIMEOUT` | `120` | seconds |
| `TTS_REMOTE_CONNECT_TIMEOUT` | `45` | generous, to survive a cold start |

`GET /health` reports which backend is live and the last remote error.

## Failure behaviour

A GPU worker can be cold, rate-limited, or down. With `TTS_REMOTE_FALLBACK=1`
the request degrades to the CPU engine rather than failing — a plainer voice
beats silence in a live conversation.

The switch happens *before* any audio is emitted (the first segment is
materialised eagerly inside the try block), so you never hear the voice change
mid-sentence.

## Cost and cold starts

An L4 runs Orpheus comfortably faster than realtime. Rough figures:

- **scale-to-zero** (`min_containers=0`, the default): cheapest, but a cold
  start costs several seconds. Memory snapshotting is enabled, which restores a
  loaded process rather than re-initialising CUDA.
- **one warm container** (`min_containers=1`): no cold starts, but you pay for
  idle GPU continuously.

For live chat, one warm container during active hours and scale-to-zero
overnight is usually the right trade. `scaledown_window` is set to 300s so a
container survives gaps in a conversation.

The CPU fallback also softens this: cold-start requests are served by Kokoro
while the GPU spins up, so the first reply is plain rather than slow.

## Untested paths

The worker has not been run end to end — this environment has no GPU and no
Modal account. Validated: the app graph constructs, the image builds are
declared correctly, the HTTP contract is exercised against a mock worker
(including ragged chunk boundaries), and the fallback works.

**Not validated:** Orpheus' control token ids (`128259`/`128009`/`128260`,
audio-code offset `128266`) and the 7-code SNAC frame deinterleaving in
`_snac_decode`. Those come from the model's tokenizer layout and are the most
likely thing to need correcting on first run. If the first deploy produces
noise rather than speech, that is where to look — compare against Canopy's
reference decoder in the Orpheus-TTS repo.

Verify with:

```bash
curl -X POST "$TTS_REMOTE_URL/stream" \
  -H "Authorization: Bearer $TTS_REMOTE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"text":"Well <laugh> that actually worked.","model":"orpheus"}' \
  --output test.pcm
ffplay -f s16le -ar 24000 -ac 1 test.pcm
```
