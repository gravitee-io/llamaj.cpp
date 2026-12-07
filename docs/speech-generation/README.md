# Speech Generation

> Turn text into speech with a speech model and its audio-generation projector, whole or streamed.

## Overview
A speech model reads the text and produces one hidden state per audio frame; its projector (an
mmproj GGUF that generates audio, `MtmdCapabilities.audioGeneration()`) turns the frames into PCM
audio. `LlamaSpeaker` drives that loop: it owns its context and sampler, while the caller owns the
`LlamaModel` and the `MtmdContext`.

The underlying llama.cpp API is experimental: it may change between llama.cpp versions.

## Key types
- `LlamaSpeaker` — `create(arena, model, mtmd, options)`, `speak(request)`, `speak(request, onAudio)` (streaming), `speak(request, delivery)`, `speak(request, delivery, onAudio)`, `sampleRate()`, `voices()`, `modelMaxFrames()`.
- `LlamaSpeaker.Request` — `of(text)`, `withVoice(name)` (a predefined voice), `withSpeakerReference(media)` (a clip to clone), `withLanguage(lang)`, `withMaxFrames(n)`.
- `LlamaSpeaker.Speech` — `sampleRate()`, `pcm()` (mono float samples in `[-1, 1]`), `frames()`, `seconds()`, `wav()` (16-bit mono WAV bytes).
- `LlamaSpeaker.Options` — `nCtx`, `nBatch`, `temperature`, `topK`, `topP`, `seed`.
- `LlamaSpeaker.Delivery` — `defaults()`, `withSpeed(speed)`, `withLoudness(lufs)`, `withCfgScale(scale)`, `withFlowSteps(n)`, `withReferenceTranscript(text)`; how to deliver a request, for models that support it.

## Usage
```java
var model = new LlamaModel(arena, Path.of("models/tts.gguf"), new LlamaModelParams(arena));
var mtmd = new MtmdContext(arena, model, Path.of("models/tts-mmproj.gguf"), new MtmdContextParams(arena));

try (var speaker = LlamaSpeaker.create(arena, model, mtmd, LlamaSpeaker.Options.defaults())) {
    var speech = speaker.speak(LlamaSpeaker.Request.of("The weather in Paris is sunny today."));
    Files.write(Path.of("weather.wav"), speech.wav());

    // Streamed: each new chunk of PCM samples as it is produced
    speaker.speak(LlamaSpeaker.Request.of("Streaming works too."), chunk -> player.write(chunk));
}
```

### From the CLI
```bash
java -jar llamaj.cpp-<ver>.jar --model tts.gguf --mmproj tts-mmproj.gguf \
  --speak "Hello there" --speech_out hello.wav [--voice <name>]
```
It prints the model's voices, then writes a 16-bit mono WAV file (`speech.wav` by default).

## Options
| Option | Default | Effect |
| --- | --- | --- |
| `nCtx` | `4096` | Context size in tokens. |
| `nBatch` | `512` | Batch and ubatch size; prompt tokens processed per step. |
| `temperature` | `0.9` | Sampling temperature of the frame codes. |
| `topK` | `50` | Top-k of the frame codes. |
| `topP` | `1.0` | Top-p of the frame codes. |
| `seed` | random | Sampling seed; fix it for reproducible audio. |

`Request.maxFrames` (default `512`) caps the frames generated; the model stops earlier at the end of speech. `modelMaxFrames()` is the model's own limit (`0` if it stops by itself), for a longer output such as music: `request.withMaxFrames(speaker.modelMaxFrames())`.

### Delivery
```java
var delivery = LlamaSpeaker.Delivery.defaults().withSpeed(1.1f).withLoudness(-16f);
var speech = speaker.speak(LlamaSpeaker.Request.of("A little faster, please."), delivery, null);

// Clone a voice, with what the clip says for the models that use it
var cloned = speaker.speak(
    LlamaSpeaker.Request.of("Hello again.").withSpeakerReference(clip),
    LlamaSpeaker.Delivery.defaults().withReferenceTranscript("Transcript of the clip."),
    null);
```

| Field | Range | Effect |
| --- | --- | --- |
| `speed` | `> 0` | Speaking speed relative to a typical pace (`1.0` = the model's pace). |
| `loudness` | `< 0` | Target loudness in LUFS. |
| `cfgScale` | `> 0` | Classifier-free guidance scale of the audio codes (`1.0` = no guidance). |
| `flowSteps` | `> 0` | Steps of the flow-matching solver; fewer is faster, with less accurate audio. |
| `referenceTranscript` | | Transcript of the request's speaker reference, to clone the voice more closely. |

A `null` field keeps the model's own behaviour. A model that does not support a field set in the delivery rejects the request with a `LlamaException`.

## Notes
- A model with predefined voices speaks with `voices().getFirst()` unless the request names another voice or gives a speaker reference; a request gives a voice or a reference, not both.
- A speaker reference is an audio clip (`MtmdAudio`) loaded at `mtmd.getAudioSampleRate()`.
- `Speech` is mono: a model that generates stereo audio is downmixed, whole and streamed.
- `speak` resets the generation state and clears the context first, so requests are independent.
- `LlamaSpeaker` is not thread-safe. `close()` frees its context and sampler, not the model or the `MtmdContext`.

## See also
- [Multimodal (Vision, Video & Audio)](../multimodal/README.md) — `MtmdContext`, capabilities, and audio input.
