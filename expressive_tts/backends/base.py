"""Backend abstraction.

A backend turns marked-up text into a stream of audio segments. Everything
above it - the markup language, chunking, streaming plumbing, the WebSocket
protocol, the client SDK - is backend-agnostic, so swapping the engine does not
change the API your app talks to.

Two exist:

``kokoro``  local, CPU, RTF 0.22. Emits the whole waveform in one forward pass.
            Expressivity is synthesised by the layer in ``pipeline.py``.
``remote``  a GPU worker running an autoregressive speech LM (Orpheus or CSM).
            Expressivity is native to the model; the layer above translates
            markup into whatever the model understands.

The split exists because of a structural difference, not a tuning one. Measured
on 4 CPU cores: 8.0 sequential forward passes per second for a 1.1B model. CSM
needs ~400 per second of audio (12.5 backbone + 387 decoder), so it lands
around RTF 6 - a ten second reply takes a minute. No quantisation closes a gap
that is about serial dependency rather than arithmetic.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from ..pipeline import AudioSegment, Metrics, SynthesisOptions


@runtime_checkable
class Backend(Protocol):
    """What every engine must provide."""

    name: str

    def stream(self, text: str, opts: SynthesisOptions | None = None,
               *, low_latency: bool = True) -> Iterator[AudioSegment]:
        """Yield audio segments as they become available."""
        ...

    def synthesize(self, text: str, opts: SynthesisOptions | None = None,
                   ) -> tuple[object, Metrics]:
        """Render everything and return one waveform plus metrics."""
        ...

    def health(self) -> dict[str, object]:
        """Readiness and diagnostic detail for /health."""
        ...


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot serve a request.

    Callers may fall back to another backend rather than failing the request.
    """
