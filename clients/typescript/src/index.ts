/**
 * Client for the Expressive TTS API.
 *
 * Two ways in:
 *
 *   `ExpressiveTTS`   one-shot and streamed HTTP synthesis
 *   `RealtimeSession` a WebSocket voice channel for live chat - push LLM text
 *                     deltas in, audio plays as sentences complete
 *
 * The realtime path is the one that replaces a hosted live-voice API. It
 * schedules PCM frames on a Web Audio clock so playback is gapless even though
 * chunks arrive at irregular intervals.
 */

export type Emotion =
  | 'neutral' | 'warm' | 'happy' | 'excited' | 'sad' | 'tender' | 'calm'
  | 'serious' | 'angry' | 'whisper' | 'playful' | 'curious' | 'empathetic'
  | 'confident' | 'nervous' | 'tired' | 'awe' | 'narrator' | (string & {});

export type AudioFormat = 'wav' | 'pcm' | 'mp3';

export interface SpeechOptions {
  voice?: string;
  emotion?: Emotion;
  /** 0-2. Scales the emotion away from or beyond neutral. */
  intensity?: number;
  /** 0.5-2. Multiplies the emotion's own pace. */
  speed?: number;
  /** Semitones, -6 to 6. */
  pitch?: number;
  format?: AudioFormat;
  bitrate?: number;
  autoBreath?: boolean;
  /** Fixes the randomised breath placement, making output reproducible. */
  seed?: number;
}

export interface ClientOptions {
  baseUrl: string;
  apiKey?: string;
  fetch?: typeof fetch;
}

export interface Voice {
  id: string;
  name: string;
  gender: string;
  locale: string;
  language: string;
  quality: string;
  recommended: boolean;
}

export interface ChunkMeta {
  type: 'chunk';
  kind: 'speech' | 'cue' | 'pause';
  text: string;
  emotion: string;
  duration: number;
}

const SAMPLE_RATE = 24000;

function toPayload(text: string, o: SpeechOptions = {}) {
  return {
    text,
    voice: o.voice,
    emotion: o.emotion,
    intensity: o.intensity,
    speed: o.speed,
    pitch: o.pitch,
    format: o.format ?? 'wav',
    bitrate: o.bitrate,
    auto_breath: o.autoBreath,
    seed: o.seed,
  };
}

export class ExpressiveTTS {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/$/, '');
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  async voices(): Promise<Voice[]> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/voices`);
    if (!res.ok) throw new Error(`voices failed: ${res.status}`);
    return (await res.json()).voices;
  }

  async emotions(): Promise<unknown> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/emotions`);
    if (!res.ok) throw new Error(`emotions failed: ${res.status}`);
    return res.json();
  }

  /** Render the whole utterance and return the encoded bytes. */
  async speech(text: string, options: SpeechOptions = {}): Promise<ArrayBuffer> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/speech`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(toPayload(text, options)),
    });
    if (!res.ok) throw new Error(`speech failed: ${res.status} ${await res.text()}`);
    return res.arrayBuffer();
  }

  /**
   * Stream audio as it renders. Yields raw chunks in the requested format;
   * with `format: 'pcm'` each chunk is signed 16-bit little-endian mono.
   */
  async *stream(
    text: string,
    options: SpeechOptions = {},
  ): AsyncGenerator<Uint8Array> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/speech/stream`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(toPayload(text, options)),
    });
    if (!res.ok) throw new Error(`stream failed: ${res.status} ${await res.text()}`);
    if (!res.body) throw new Error('stream failed: response has no body');

    const reader = res.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) yield value;
      }
    } finally {
      reader.releaseLock();
    }
  }

  /** Convenience: fetch and play in the browser, resolving when playback ends. */
  async play(text: string, options: SpeechOptions = {}): Promise<void> {
    const buffer = await this.speech(text, { ...options, format: 'wav' });
    const ctx = new AudioContext();
    try {
      const decoded = await ctx.decodeAudioData(buffer.slice(0));
      const source = ctx.createBufferSource();
      source.buffer = decoded;
      source.connect(ctx.destination);
      await new Promise<void>((resolve) => {
        source.onended = () => resolve();
        source.start();
      });
    } finally {
      await ctx.close();
    }
  }
}

export interface RealtimeOptions extends SpeechOptions {
  /**
   * Seconds of lead time before the first scheduled frame. Small values feel
   * more responsive; raise it if you hear gaps on an unreliable network.
   */
  jitterBufferSeconds?: number;
  onChunk?: (meta: ChunkMeta) => void;
  onError?: (message: string) => void;
  onOpen?: () => void;
  onClose?: () => void;
  /** Called when a dispatched utterance has fully streamed. */
  onFlushed?: (info: { duration: number; elapsed: number }) => void;
}

/**
 * A live voice channel.
 *
 * ```ts
 * const session = new RealtimeSession('wss://your-app.vercel.app/v1/realtime');
 * await session.connect();
 * session.configure({ voice: 'af_heart', emotion: 'warm' });
 *
 * for await (const delta of llmStream) session.append(delta);
 * session.flush();
 * ```
 *
 * `append` buffers server-side and speaks each sentence the moment it is
 * complete, so the reply begins before the model has finished writing it.
 */
export class RealtimeSession {
  private ws?: WebSocket;
  private ctx?: AudioContext;
  private playHead = 0;
  private readonly options: RealtimeOptions;
  private readonly url: string;
  private readonly apiKey?: string;

  constructor(url: string, options: RealtimeOptions = {}, apiKey?: string) {
    this.url = url;
    this.options = options;
    this.apiKey = apiKey;
  }

  get connected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  async connect(): Promise<void> {
    const url = this.apiKey
      ? `${this.url}${this.url.includes('?') ? '&' : '?'}api_key=${encodeURIComponent(this.apiKey)}`
      : this.url;

    this.ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
    // Browsers start contexts suspended until a user gesture.
    if (this.ctx.state === 'suspended') await this.ctx.resume();

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        this.options.onOpen?.();
        resolve();
      };
      ws.onerror = () => reject(new Error('websocket connection failed'));
      ws.onclose = () => this.options.onClose?.();
      ws.onmessage = (event) => this.handle(event);
      this.ws = ws;
    });

    if (this.options.voice || this.options.emotion) {
      this.configure(this.options);
    }
  }

  private handle(event: MessageEvent): void {
    if (typeof event.data === 'string') {
      const msg = JSON.parse(event.data);
      if (msg.type === 'chunk') this.options.onChunk?.(msg as ChunkMeta);
      else if (msg.type === 'error') this.options.onError?.(msg.message);
      else if (msg.type === 'flushed') this.options.onFlushed?.(msg);
      return;
    }
    this.enqueue(event.data as ArrayBuffer);
  }

  /**
   * Schedule a PCM16 frame on the audio clock.
   *
   * Each frame starts exactly where the previous one ended rather than "now",
   * which is what keeps irregularly-arriving chunks seamless. If the clock has
   * already passed the play head (a stall), we restart slightly ahead of it.
   */
  private enqueue(data: ArrayBuffer): void {
    if (!this.ctx || data.byteLength === 0) return;

    const pcm = new Int16Array(data);
    const buffer = this.ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;

    const lead = this.options.jitterBufferSeconds ?? 0.08;
    const now = this.ctx.currentTime;
    if (this.playHead < now) this.playHead = now + lead;

    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.ctx.destination);
    source.start(this.playHead);
    this.playHead += buffer.duration;
  }

  private send(message: Record<string, unknown>): void {
    if (!this.connected) throw new Error('realtime session is not connected');
    this.ws!.send(JSON.stringify(message));
  }

  configure(options: SpeechOptions): void {
    this.send({
      type: 'configure',
      voice: options.voice,
      emotion: options.emotion,
      intensity: options.intensity,
      speed: options.speed,
      pitch: options.pitch,
      auto_breath: options.autoBreath,
      seed: options.seed,
    });
  }

  /** Feed a text delta. Complete sentences are spoken as they land. */
  append(text: string): void {
    this.send({ type: 'append', text });
  }

  /** Speak whatever is buffered, without waiting for a sentence end. */
  flush(): void {
    this.send({ type: 'flush' });
  }

  /**
   * Speak one utterance immediately, bypassing the buffer.
   *
   * Any options given here also become the session default, matching the
   * server's behaviour.
   */
  speak(text: string, options: SpeechOptions = {}): void {
    this.send({
      type: 'speak',
      text,
      voice: options.voice,
      emotion: options.emotion,
      intensity: options.intensity,
      speed: options.speed,
      pitch: options.pitch,
      auto_breath: options.autoBreath,
      seed: options.seed,
    });
  }

  /** Barge-in: drop buffered text and stop scheduling new audio. */
  cancel(): void {
    this.send({ type: 'cancel' });
    if (this.ctx) this.playHead = this.ctx.currentTime;
  }

  async close(): Promise<void> {
    this.ws?.close();
    this.ws = undefined;
    if (this.ctx) {
      await this.ctx.close();
      this.ctx = undefined;
    }
  }
}

/** Decode raw PCM16 into an AudioBuffer, for callers driving playback themselves. */
export function pcm16ToAudioBuffer(ctx: BaseAudioContext, data: ArrayBuffer): AudioBuffer {
  const pcm = new Int16Array(data);
  const buffer = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;
  return buffer;
}

export { SAMPLE_RATE };
