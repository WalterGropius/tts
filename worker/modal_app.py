"""Modal GPU worker for expressive speech synthesis.

Deploy:

    pip install modal && modal setup
    modal deploy worker/modal_app.py

Then point the Vercel app at the printed URL:

    TTS_REMOTE_URL=https://<you>--expressive-tts-web.modal.run
    TTS_REMOTE_TOKEN=<same value as the WORKER_TOKEN secret>
    TTS_REMOTE_MODEL=orpheus        # or csm

Two models, same streaming interface:

``orpheus``  Canopy Labs, Llama-3B + SNAC codec, Apache-2.0, ungated.
             Native paralinguistic tags - <laugh> <sigh> <gasp> <groan>
             <yawn> <cough> <sniffle> <chuckle> - which our markup maps onto
             directly. Default because it needs no licence acceptance and its
             tag vocabulary is what makes the expressive markup meaningful.

``csm``      Sesame CSM-1B, Llama-1B backbone + Mimi codec. Conversational and
             excellent, but *gated on Hugging Face*: you must accept the terms
             on the model page and set an HF_TOKEN secret, or startup fails.
             It has no tag vocabulary, so expressivity comes from context and
             reference audio rather than markup.

Why a GPU at all: these are autoregressive codec LMs. CSM emits ~400 strictly
sequential forward passes per second of audio; measured on 4 CPU cores a 1.1B
model sustains 8 passes/sec, which puts CSM around RTF 6 - a ten second reply
takes a minute. On an L4 it runs comfortably faster than realtime.
"""

# NB: no `from __future__ import annotations` here. Modal resolves class
# parameter types at decoration time, and stringised annotations break its
# serde registry ("No class parameter encoder implemented for type `str`").

import modal

APP_NAME = "expressive-tts"

# Keep heavyweight imports inside the image, not the local process; this file
# is imported by `modal deploy` on a machine with no CUDA.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "transformers>=4.52.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.34.0",
        "snac==1.2.1",           # Orpheus' codec
        "numpy<3",
        "fastapi>=0.115.0",
        "soundfile",
    )
)

app = modal.App(APP_NAME, image=image)

# Weights are baked into a volume so cold starts do not re-download gigabytes.
model_volume = modal.Volume.from_name("expressive-tts-models", create_if_missing=True)
MODEL_DIR = "/models"

ORPHEUS_REPO = "canopylabs/orpheus-3b-0.1-ft"
CSM_REPO = "sesame/csm-1b"
SNAC_REPO = "hubertsiuzdak/snac_24khz"

SAMPLE_RATE = 24_000

# Secrets. WORKER_TOKEN authenticates callers; HF_TOKEN is only needed for CSM,
# which is a gated repo.
secrets = [modal.Secret.from_name("expressive-tts-secrets", required_keys=[])]


@app.function(image=image, volumes={MODEL_DIR: model_volume},
              secrets=secrets, timeout=3600)
def download_weights(model: str = "orpheus") -> str:
    """Populate the model volume. Run once before deploying.

        modal run worker/modal_app.py::download_weights --model orpheus
    """
    import os

    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if model == "orpheus":
        snapshot_download(ORPHEUS_REPO, local_dir=f"{MODEL_DIR}/orpheus")
        snapshot_download(SNAC_REPO, local_dir=f"{MODEL_DIR}/snac")
    elif model == "csm":
        if not token:
            raise RuntimeError(
                "CSM-1B is gated. Accept the terms at "
                "https://huggingface.co/sesame/csm-1b then add HF_TOKEN to the "
                "'expressive-tts-secrets' Modal secret.")
        snapshot_download(CSM_REPO, local_dir=f"{MODEL_DIR}/csm", token=token)
    else:
        raise ValueError(f"unknown model {model!r}")

    model_volume.commit()
    return f"{model} weights ready"


@app.cls(
    image=image,
    gpu="L4",                      # ~4x realtime for Orpheus; A10G/A100 for more headroom
    volumes={MODEL_DIR: model_volume},
    secrets=secrets,
    scaledown_window=300,          # keep warm 5 min between calls
    min_containers=0,              # scale to zero; raise to 1 to kill cold starts
    timeout=600,
    # Snapshot the loaded process so a cold start restores in seconds rather
    # than re-initialising CUDA and re-reading weights.
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class Synthesizer:
    model_name: str = modal.parameter(default="orpheus")

    @modal.enter()
    def load(self) -> None:
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.model_name == "orpheus":
            self._load_orpheus()
        else:
            self._load_csm()

    # -- Orpheus -----------------------------------------------------------

    def _load_orpheus(self) -> None:
        import torch
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = f"{MODEL_DIR}/orpheus"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16).to(self.device).eval()
        self.snac = SNAC.from_pretrained(f"{MODEL_DIR}/snac").to(self.device).eval()

    def _orpheus_prompt(self, text: str, voice: str) -> "object":
        """Orpheus conditions on a `voice: text` prefix wrapped in control ids."""
        import torch

        voice = voice or "tara"
        prompt = f"{voice}: {text}"
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        # 128259 = start of human turn, 128009/128260 close it. These constants
        # come from Orpheus' tokenizer layout, not from Llama's.
        start = torch.tensor([[128259]], dtype=torch.int64)
        end = torch.tensor([[128009, 128260]], dtype=torch.int64)
        return torch.cat([start, ids, end], dim=1).to(self.device)

    def _orpheus_stream(self, text: str, voice: str, seed: int | None):
        """Generate SNAC codes and decode them in frames as they arrive."""
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        input_ids = self._orpheus_prompt(text, voice)

        from transformers import TextIteratorStreamer  # noqa: F401  (kept for parity)

        # Orpheus emits 7 codes per 12.5 Hz frame. Decode in groups of 7 so
        # audio starts flowing long before generation finishes.
        buffer: list[int] = []
        past = None
        cur = input_ids
        generated = 0
        max_tokens = 7 * 12 * 60  # ~60 s ceiling

        with torch.no_grad():
            while generated < max_tokens:
                out = self.model(cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                token = int(torch.multinomial(
                    torch.softmax(logits / 0.6, dim=-1), 1).item())
                if token in (128258, 128009, self.tokenizer.eos_token_id):
                    break
                cur = torch.tensor([[token]], device=self.device)
                generated += 1

                code = token - 128266   # start of the audio-code range
                if code < 0:
                    continue
                buffer.append(code)
                if len(buffer) >= 28:     # 4 frames - enough for a clean decode
                    chunk, buffer = buffer[:28], buffer[28:]
                    audio = self._snac_decode(chunk)
                    if audio is not None:
                        yield audio

        if len(buffer) >= 7:
            usable = (len(buffer) // 7) * 7
            audio = self._snac_decode(buffer[:usable])
            if audio is not None:
                yield audio

    def _snac_decode(self, codes: list[int]):
        """Deinterleave 7-code frames into SNAC's three hierarchical levels."""
        import torch

        frames = len(codes) // 7
        if frames == 0:
            return None
        l1, l2, l3 = [], [], []
        for i in range(frames):
            f = codes[i * 7:(i + 1) * 7]
            l1.append(f[0] % 4096)
            l2.extend([f[1] % 4096, f[4] % 4096])
            l3.extend([f[2] % 4096, f[3] % 4096, f[5] % 4096, f[6] % 4096])
        with torch.no_grad():
            layers = [
                torch.tensor(l1, device=self.device).unsqueeze(0),
                torch.tensor(l2, device=self.device).unsqueeze(0),
                torch.tensor(l3, device=self.device).unsqueeze(0),
            ]
            audio = self.snac.decode(layers)
        return audio.squeeze().float().cpu().numpy()

    # -- CSM ---------------------------------------------------------------

    def _load_csm(self) -> None:
        import torch
        from transformers import AutoProcessor, CsmForConditionalGeneration

        path = f"{MODEL_DIR}/csm"
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = CsmForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16).to(self.device).eval()

    def _csm_stream(self, text: str, voice: str, seed: int | None):
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        speaker = 0 if not voice or voice.startswith(("a", "f")) else 1
        inputs = self.processor(
            f"[{speaker}]{text}", add_special_tokens=True, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            audio = self.model.generate(**inputs, output_audio=True,
                                        max_new_tokens=1024)
        # CSM generates a whole utterance; the caller still gets it in chunks so
        # playback can start before the transfer completes.
        wave = audio[0].float().cpu().numpy()
        step = SAMPLE_RATE // 4
        for i in range(0, len(wave), step):
            yield wave[i:i + step]

    # -- entrypoint --------------------------------------------------------

    @modal.method()
    def stream(self, text: str, voice: str = "", seed: int | None = None):
        gen = (self._orpheus_stream if self.model_name == "orpheus"
               else self._csm_stream)
        for audio in gen(text, voice, seed):
            yield _to_pcm16(audio)


@app.function(image=image, secrets=secrets, timeout=600)
@modal.asgi_app()
def web():
    """HTTP surface the Vercel function calls."""
    import os

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse

    api = FastAPI(title="Expressive TTS worker")
    expected = os.environ.get("WORKER_TOKEN", "")

    def check(request: Request) -> None:
        if not expected:
            return
        supplied = request.headers.get("authorization", "")
        if supplied.removeprefix("Bearer ").strip() != expected:
            raise HTTPException(401, "invalid worker token")

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "sample_rate": SAMPLE_RATE}

    @api.post("/stream")
    async def stream(request: Request) -> StreamingResponse:
        check(request)
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")

        synth = Synthesizer(model_name=body.get("model", "orpheus"))

        def chunks():
            yield from synth.stream.remote_gen(
                text, body.get("voice", ""), body.get("seed"))

        return StreamingResponse(chunks(), media_type="audio/L16",
                                 headers={"X-Sample-Rate": str(SAMPLE_RATE)})

    return api


def _to_pcm16(audio) -> bytes:
    import numpy as np

    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()
