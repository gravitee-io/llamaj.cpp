/*
 * Copyright © 2015 The Gravitee team (http://gravitee.io)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.gravitee.llama.cpp;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

/**
 * What a media file holds, read from its headers without decoding it: the kind of media, the size
 * of an image or of the frames of a video, the source sample rate of an audio clip, and the
 * duration and frame count when the container declares them.
 * <p>
 * Recognises the formats the multimodal helpers decode: images (jpg, png, bmp, gif, …), audio
 * (wav, mp3, flac) and, with a native build that includes the video decoder, video. No
 * {@link MtmdContext} is needed and the call is thread-safe.
 *
 * <pre>{@code
 * MediaMeta.of(bytes).ifPresent(meta -> System.out.println(meta.type() + " " + meta.duration()));
 * }</pre>
 *
 * @param type       The kind of media
 * @param width      Width in pixels of an image or of the frames of a video, 0 otherwise
 * @param height     Height in pixels of an image or of the frames of a video, 0 otherwise
 * @param sampleRate Sample rate in Hz of an audio clip, at the source rate, 0 otherwise
 * @param duration   Duration in seconds of an audio clip or a video, -1 if unknown
 * @param nFrames    Frame count of a video, -1 if unknown
 *
 * @author Rémi SULTAN (remi.sultan at graviteesource.com)
 * @author GraviteeSource Team
 */
public record MediaMeta(
  Type type,
  int width,
  int height,
  int sampleRate,
  float duration,
  int nFrames
) {
  /** The kind of a media file. */
  public enum Type {
    IMAGE,
    AUDIO,
    VIDEO,
  }

  private static final int RECOGNISED = 0;

  /**
   * Reads the metadata of a media file held in memory.
   *
   * @param bytes The encoded file
   * @return The metadata, or empty if the format is not recognised
   */
  public static Optional<MediaMeta> of(byte[] bytes) {
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment buf = arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes);
      MemorySegment out = LlamaRuntime.mtmd_helper_media_meta_allocate(arena);
      int status = LlamaRuntime.mtmd_helper_get_media_meta(
        buf,
        bytes.length,
        LlamaRuntime.mtmd_helper_init_opt_default(arena),
        out
      );
      if (status != RECOGNISED) {
        return Optional.empty();
      }
      Type type = switch (
        LlamaRuntime.<Integer>mtmd_helper_media_meta_field(out, "type")
      ) {
        case 1 -> Type.IMAGE;
        case 2 -> Type.AUDIO;
        case 3 -> Type.VIDEO;
        default -> null;
      };
      if (type == null) {
        return Optional.empty();
      }
      return Optional.of(
        new MediaMeta(
          type,
          LlamaRuntime.<Integer>mtmd_helper_media_meta_field(out, "width"),
          LlamaRuntime.<Integer>mtmd_helper_media_meta_field(out, "height"),
          LlamaRuntime.<Integer>mtmd_helper_media_meta_field(
            out,
            "sample_rate"
          ),
          LlamaRuntime.<Float>mtmd_helper_media_meta_field(out, "duration"),
          LlamaRuntime.<Integer>mtmd_helper_media_meta_field(out, "n_frames")
        )
      );
    }
  }

  /**
   * Reads the metadata of a media file.
   *
   * @param path The file
   * @return The metadata, or empty if the format is not recognised
   * @throws IOException if the file cannot be read
   */
  public static Optional<MediaMeta> of(Path path) throws IOException {
    return of(Files.readAllBytes(path));
  }
}
