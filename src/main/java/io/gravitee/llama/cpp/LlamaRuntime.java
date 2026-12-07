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

import io.gravitee.llama.cpp.platform.PlatformResolver;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

/**
 * @author Rémi SULTAN (remi.sultan at graviteesource.com)
 * @author GraviteeSource Team
 */
public final class LlamaRuntime {

  private static final Class<MemorySegment> MEM_SEG_CLASS = MemorySegment.class;

  private static final String pkg = PlatformResolver.platform().getPackage();
  private static final String runtime = PlatformResolver.platform().runtime();
  private static final String basePackage =
    "io.gravitee.llama.cpp.%s.".formatted(pkg);

  /**
   * Resolved jextract methods, keyed by class + name + signature.
   *
   * <p>Every native call funnels through {@link #invoke}, and resolving it means a
   * {@code Class.forName} plus a {@code getMethod} scan that allocates a fresh defensive
   * {@link Method} copy — on a generated binding class with hundreds of static methods, on every
   * single call. The per-token path alone does roughly six of these per sequence.
   *
   * <p>The cache can never go stale: {@link #basePackage} is resolved once at class initialization
   * from {@link PlatformResolver}, so a key always maps to the same method. {@code Method} is safe
   * to share across threads as long as it is not mutated, and nothing here calls
   * {@code setAccessible}. Size is bounded by the number of distinct bindings — a few hundred.
   *
   * <p>Deliberately not {@code MethodHandle}: the cost being removed is the <em>lookup</em>, not the
   * call. {@code Method.invoke} is intrinsified after warmup, whereas a non-constant handle pulled
   * from a map cannot be inlined and {@code invokeWithArguments} adds runtime {@code asType}
   * adaptation — usually slower than cached reflection.
   */
  private static final ConcurrentHashMap<MethodKey, Method> METHOD_CACHE =
    new ConcurrentHashMap<>();

  /** Resolved bindings currently cached. Visible for tests. */
  static int methodCacheSize() {
    return METHOD_CACHE.size();
  }

  /**
   * Cache key. Not a record: records compare array components by identity, so the
   * {@code Class<?>[]} signature would never match and every lookup would silently miss.
   *
   * <p>Package-private so that equality can be unit-tested without loading native libraries —
   * a broken {@code equals} here is invisible at runtime, costing only performance.
   */
  static final class MethodKey {

    private final String className;
    private final String methodName;
    private final Class<?>[] parameterTypes;
    private final int hash;

    MethodKey(String className, String methodName, Class<?>[] parameterTypes) {
      this.className = className;
      this.methodName = methodName;
      this.parameterTypes = parameterTypes;
      this.hash =
        31 * (31 * className.hashCode() + methodName.hashCode()) +
        Arrays.hashCode(parameterTypes);
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof MethodKey other)) {
        return false;
      }
      return (
        hash == other.hash &&
        className.equals(other.className) &&
        methodName.equals(other.methodName) &&
        Arrays.equals(parameterTypes, other.parameterTypes)
      );
    }

    @Override
    public int hashCode() {
      return hash;
    }
  }

  private LlamaRuntime() {}

  /* load backends */
  public static void llama_backend_init() {
    llama_h("llama_backend_init", new Class<?>[] {});
  }

  public static void ggml_backend_load_all_from_path(Arena arena, String path) {
    llama_h(
      "ggml_backend_load_all_from_path",
      new Class<?>[] { MemorySegment.class },
      arena.allocateFrom(path)
    );
  }

  /**
   * Loads a single backend from a specific shared library path.
   * Use this instead of {@link #ggml_backend_load_all_from_path} when you want
   * to load only specific backends (e.g., only CPU, only Metal, only RPC).
   *
   * @param arena The Arena for memory allocation.
   * @param path  Absolute path to the backend shared library
   *              (e.g., "/path/to/libggml-metal.dylib" or "/path/to/libggml-rpc.so").
   * @return A MemorySegment handle to the registered backend (ggml_backend_reg_t),
   *         or NULL if loading failed.
   */
  public static MemorySegment ggml_backend_load(Arena arena, String path) {
    return llama_h(
      "ggml_backend_load",
      new Class<?>[] { MEM_SEG_CLASS },
      arena.allocateFrom(path)
    );
  }

  public static void llama_backend_free() {
    llama_h("llama_backend_free", new Class<?>[] {});
  }

  public static long ggml_backend_reg_count() {
    return llama_h("ggml_backend_reg_count", new Class<?>[] {});
  }

  /**
   * Returns a handle to the backend registry entry at the given index.
   * @param index Index in the backend registry (0-based).
   * @return A MemorySegment handle to the registry entry (ggml_backend_reg_t).
   */
  public static MemorySegment ggml_backend_reg_get(long index) {
    return llama_h(
      "ggml_backend_reg_get",
      new Class<?>[] { long.class },
      index
    );
  }

  /**
   * Returns the name of a backend registry entry.
   * @param reg A MemorySegment handle to the registry entry (ggml_backend_reg_t).
   * @return A MemorySegment pointing to the name string.
   */
  public static MemorySegment ggml_backend_reg_name(MemorySegment reg) {
    return llama_h(
      "ggml_backend_reg_name",
      new Class<?>[] { MEM_SEG_CLASS },
      reg
    );
  }

  /**
   * Returns the number of devices in a specific backend registry entry.
   * @param reg A MemorySegment handle to the registry entry (ggml_backend_reg_t).
   * @return The number of devices in this backend.
   */
  public static long ggml_backend_reg_dev_count(MemorySegment reg) {
    return llama_h(
      "ggml_backend_reg_dev_count",
      new Class<?>[] { MEM_SEG_CLASS },
      reg
    );
  }

  /**
   * Returns a device handle from a specific backend registry entry.
   * @param reg   A MemorySegment handle to the registry entry (ggml_backend_reg_t).
   * @param index The device index within this backend (0-based).
   * @return A MemorySegment handle to the device (ggml_backend_dev_t).
   */
  public static MemorySegment ggml_backend_reg_dev_get(
    MemorySegment reg,
    long index
  ) {
    return llama_h(
      "ggml_backend_reg_dev_get",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      reg,
      index
    );
  }

  /**
   * Returns the total number of backend devices available.
   * @return The number of devices across all registered backends.
   */
  public static long ggml_backend_dev_count() {
    return llama_h("ggml_backend_dev_count", new Class<?>[] {});
  }

  /**
   * Returns a handle to the backend device at the given index.
   * @param index Index of the device (0-based).
   * @return A MemorySegment handle to the device (ggml_backend_dev_t).
   */
  public static MemorySegment ggml_backend_dev_get(long index) {
    return llama_h(
      "ggml_backend_dev_get",
      new Class<?>[] { long.class },
      index
    );
  }

  /**
   * Returns the name of a backend device.
   * @param device A MemorySegment handle to the device (ggml_backend_dev_t).
   * @return A MemorySegment pointing to the name string.
   */
  public static MemorySegment ggml_backend_dev_name(MemorySegment device) {
    return llama_h(
      "ggml_backend_dev_name",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  /**
   * Returns the description of a backend device.
   * @param device A MemorySegment handle to the device (ggml_backend_dev_t).
   * @return A MemorySegment pointing to the description string.
   */
  public static MemorySegment ggml_backend_dev_description(
    MemorySegment device
  ) {
    return llama_h(
      "ggml_backend_dev_description",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  /**
   * Returns the backend registry entry that a device belongs to.
   * @param device A MemorySegment handle to the device (ggml_backend_dev_t).
   * @return A MemorySegment handle to the registry entry (ggml_backend_reg_t).
   */
  public static MemorySegment ggml_backend_dev_backend_reg(
    MemorySegment device
  ) {
    return llama_h(
      "ggml_backend_dev_backend_reg",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  /**
   * Checks if RPC backend support is available.
   * @return true if the loaded llama.cpp library was built with RPC support.
   */
  public static boolean llama_supports_rpc() {
    return llama_h("llama_supports_rpc", new Class<?>[] {});
  }

  /**
   * Registers a remote RPC server as a backend device.
   * Must be called after {@link #ggml_backend_load_all_from_path} and before model loading.
   * The RPC server will appear as an additional compute device that the scheduler
   * can use for distributing model weights and KV-cache.
   *
   * @param arena The Arena for memory allocation.
   * @param endpoint The RPC server endpoint in "host:port" format (e.g., "192.168.1.10:50052").
   * @return A MemorySegment handle to the registered backend registry entry (ggml_backend_reg_t).
   */
  public static MemorySegment ggml_backend_rpc_add_server(
    Arena arena,
    String endpoint
  ) {
    return llama_h(
      "ggml_backend_rpc_add_server",
      new Class<?>[] { MEM_SEG_CLASS },
      arena.allocateFrom(endpoint)
    );
  }

  /**
   * Queries the memory available on a remote RPC device.
   *
   * @param arena    The Arena for memory allocation.
   * @param endpoint The RPC server endpoint in "host:port" format.
   * @param device   The device index on the remote server (usually 0).
   * @return An array of two longs: [freeMemory, totalMemory] in bytes.
   */
  public static long[] ggml_backend_rpc_get_device_memory(
    Arena arena,
    String endpoint,
    int device
  ) {
    var freeSegment = arena.allocate(ValueLayout.JAVA_LONG);
    var totalSegment = arena.allocate(ValueLayout.JAVA_LONG);
    llama_h(
      "ggml_backend_rpc_get_device_memory",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS, MEM_SEG_CLASS },
      arena.allocateFrom(endpoint),
      device,
      freeSegment,
      totalSegment
    );
    return new long[] {
      freeSegment.get(ValueLayout.JAVA_LONG, 0),
      totalSegment.get(ValueLayout.JAVA_LONG, 0),
    };
  }

  /* logging */
  public static void llama_log_set(MemorySegment m1, MemorySegment m2) {
    llama_h(
      "llama_log_set",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      m1,
      m2
    );
  }

  public static void ggml_log_set(MemorySegment m1, MemorySegment m2) {
    llama_h(
      "ggml_log_set",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      m1,
      m2
    );
  }

  public static void mtmd_log_set(MemorySegment m1, MemorySegment m2) {
    llama_h(
      "mtmd_log_set",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      m1,
      m2
    );
  }

  /* Model Parameters */
  public static MemorySegment llama_model_default_params(Arena arena) {
    return llama_h(
      "llama_model_default_params",
      new Class<?>[] { SegmentAllocator.class },
      arena
    );
  }

  public static long llama_max_devices() {
    return llama_h("llama_max_devices", new Class<?>[] {});
  }

  /** The loaded llama.cpp library version string (v0.4.0+), e.g. {@code "0.4.0"}. */
  public static String llama_version() {
    MemorySegment version = llama_h("llama_version", new Class<?>[] {});
    return version.reinterpret(Long.MAX_VALUE).getString(0);
  }

  public static int n_gpu_layers(MemorySegment segment) {
    return llama_model_params(
      "n_gpu_layers",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_gpu_layers(MemorySegment segment, int layers) {
    llama_model_params(
      "n_gpu_layers",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      layers
    );
  }

  public static int split_mode(MemorySegment segment) {
    return llama_model_params(
      "split_mode",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void split_mode(MemorySegment segment, int ordinal) {
    llama_model_params(
      "split_mode",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      ordinal
    );
  }

  public static int main_gpu(MemorySegment segment) {
    return llama_model_params(
      "main_gpu",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void main_gpu(MemorySegment segment, int mainGpu) {
    llama_model_params(
      "main_gpu",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      mainGpu
    );
  }

  public static MemorySegment tensor_split(MemorySegment segment) {
    return llama_model_params(
      "tensor_split",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void tensor_split(
    MemorySegment segment,
    MemorySegment tensorSplit
  ) {
    llama_model_params(
      "tensor_split",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      segment,
      tensorSplit
    );
  }

  /**
   * Gets the devices list from model params.
   * @param segment The llama_model_params struct.
   * @return A MemorySegment pointer to the NULL-terminated device array.
   */
  public static MemorySegment devices(MemorySegment segment) {
    return llama_model_params(
      "devices",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  /**
   * Sets the devices list on model params.
   * Must be a NULL-terminated array of ggml_backend_dev_t pointers.
   * When set, only these devices will be used for offloading.
   *
   * @param segment The llama_model_params struct.
   * @param devices A MemorySegment pointing to a NULL-terminated device array.
   */
  public static void devices(MemorySegment segment, MemorySegment devices) {
    llama_model_params(
      "devices",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      segment,
      devices
    );
  }

  /**
   * Sets the tensor buffer type overrides on model params: an array of
   * {@code llama_model_tensor_buft_override} entries ended by a {@code {NULL, NULL}} entry.
   */
  public static void tensor_buft_overrides(
    MemorySegment segment,
    MemorySegment overrides
  ) {
    llama_model_params(
      "tensor_buft_overrides",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      segment,
      overrides
    );
  }

  public static MemorySegment llama_model_tensor_buft_override_array(
    Arena arena,
    long count
  ) {
    return invoke(
      "llama_model_tensor_buft_override",
      "allocateArray",
      new Class<?>[] { long.class, SegmentAllocator.class },
      count,
      arena
    );
  }

  public static void llama_model_tensor_buft_override_set(
    MemorySegment array,
    long index,
    MemorySegment pattern,
    MemorySegment bufferType
  ) {
    MemorySegment entry = invoke(
      "llama_model_tensor_buft_override",
      "asSlice",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      array,
      index
    );
    invoke(
      "llama_model_tensor_buft_override",
      "pattern",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      entry,
      pattern
    );
    invoke(
      "llama_model_tensor_buft_override",
      "buft",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      entry,
      bufferType
    );
  }

  public static MemorySegment ggml_backend_dev_by_type(int type) {
    return llama_h(
      "ggml_backend_dev_by_type",
      new Class<?>[] { int.class },
      type
    );
  }

  public static MemorySegment ggml_backend_dev_buffer_type(
    MemorySegment device
  ) {
    return llama_h(
      "ggml_backend_dev_buffer_type",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  public static MemorySegment ggml_backend_dev_host_buffer_type(
    MemorySegment device
  ) {
    return llama_h(
      "ggml_backend_dev_host_buffer_type",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  public static String ggml_backend_buft_name(MemorySegment bufferType) {
    MemorySegment name = llama_h(
      "ggml_backend_buft_name",
      new Class<?>[] { MEM_SEG_CLASS },
      bufferType
    );
    return name.reinterpret(Long.MAX_VALUE).getString(0);
  }

  public static boolean vocab_only(MemorySegment segment) {
    return llama_model_params(
      "vocab_only",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void vocab_only(MemorySegment segment, boolean vocabOnly) {
    llama_model_params(
      "vocab_only",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      vocabOnly
    );
  }

  // llama.cpp b10276 merged use_mmap/use_mlock into the llama_load_mode enum,
  // a bitmask: LLAMA_LOAD_MODE_MMAP = 1, LLAMA_LOAD_MODE_MLOCK = 2.
  // v0.4.0 made the default LLAMA_LOAD_MODE_AUTO = -1, which upstream resolves to
  // mmap (llama-model-loader.cpp). Bit-twiddling -1 yields an invalid enum value
  // that GGML_ABORTs in llama_load_mode_name(), so AUTO is normalised to MMAP
  // before any bit is read or written.
  private static final int LOAD_MODE_AUTO = -1;
  private static final int LOAD_MODE_MMAP = 1;
  private static final int LOAD_MODE_MLOCK = 2;

  private static int load_mode(MemorySegment segment) {
    return llama_model_params(
      "load_mode",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  private static void load_mode(MemorySegment segment, int loadMode) {
    llama_model_params(
      "load_mode",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      loadMode
    );
  }

  private static int effectiveLoadMode(MemorySegment segment) {
    int mode = load_mode(segment);
    return mode == LOAD_MODE_AUTO ? LOAD_MODE_MMAP : mode;
  }

  private static void setLoadModeBit(
    MemorySegment segment,
    int bit,
    boolean enabled
  ) {
    int mode = effectiveLoadMode(segment);
    load_mode(segment, enabled ? (mode | bit) : (mode & ~bit));
  }

  public static boolean use_mmap(MemorySegment segment) {
    return (effectiveLoadMode(segment) & LOAD_MODE_MMAP) != 0;
  }

  public static void use_mmap(MemorySegment segment, boolean useMmap) {
    setLoadModeBit(segment, LOAD_MODE_MMAP, useMmap);
  }

  public static boolean use_mlock(MemorySegment segment) {
    return (effectiveLoadMode(segment) & LOAD_MODE_MLOCK) != 0;
  }

  // v0.4.0+: on-demand tensor reading (llama_lazy_mode): OFF = 0, AUTO = 1, ON = 2
  public static int lazy_mode(MemorySegment segment) {
    return llama_model_params(
      "lazy_mode",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void lazy_mode(MemorySegment segment, int lazyMode) {
    llama_model_params(
      "lazy_mode",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      lazyMode
    );
  }

  public static void use_mlock(MemorySegment segment, boolean useMlock) {
    setLoadModeBit(segment, LOAD_MODE_MLOCK, useMlock);
  }

  public static boolean check_tensors(MemorySegment segment) {
    return llama_model_params(
      "check_tensors",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void check_tensors(
    MemorySegment segment,
    boolean checkTensors
  ) {
    llama_model_params(
      "check_tensors",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      checkTensors
    );
  }

  /* Model */
  public static MemorySegment llama_model_load_from_file(
    MemorySegment modelPath,
    MemorySegment path
  ) {
    return llama_h(
      "llama_model_load_from_file",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      modelPath,
      path
    );
  }

  public static MemorySegment llama_adapter_lora_init(
    MemorySegment model,
    MemorySegment path
  ) {
    return llama_h(
      "llama_adapter_lora_init",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      model,
      path
    );
  }

  public static int llama_set_adapters_lora(
    MemorySegment ctx,
    MemorySegment adapters,
    long nAdapters,
    MemorySegment scales
  ) {
    return llama_h(
      "llama_set_adapters_lora",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        MEM_SEG_CLASS,
      },
      ctx,
      adapters,
      nAdapters,
      scales
    );
  }

  /* Multimodal (mtmd) functions */

  public static MemorySegment mtmd_init_from_file(
    MemorySegment mmprojPath,
    MemorySegment llamaModel,
    MemorySegment mtmdParams
  ) {
    return llama_h(
      "mtmd_init_from_file",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, MEM_SEG_CLASS },
      mmprojPath,
      llamaModel,
      mtmdParams
    );
  }

  public static void mtmd_free(MemorySegment mtmdContext) {
    llama_h("mtmd_free", new Class<?>[] { MEM_SEG_CLASS }, mtmdContext);
  }

  public static MemorySegment mtmd_context_params_default(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "mtmd_context_params_default",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static boolean mtmd_support_vision(MemorySegment mtmdContext) {
    return llama_h(
      "mtmd_support_vision",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
  }

  public static String mtmd_get_marker(MemorySegment mtmdContext) {
    MemorySegment ptr = llama_h(
      "mtmd_get_marker",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
    if (ptr == null || ptr.address() == 0) {
      return null;
    }
    return ptr.reinterpret(Long.MAX_VALUE).getString(0);
  }

  public static boolean mtmd_support_audio(MemorySegment mtmdContext) {
    return llama_h(
      "mtmd_support_audio",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
  }

  public static int mtmd_get_audio_sample_rate(MemorySegment mtmdContext) {
    return llama_h(
      "mtmd_get_audio_sample_rate",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
  }

  public static int mtmd_encode_chunk(
    MemorySegment mtmdContext,
    MemorySegment mtmdInputChunkSegment
  ) {
    return llama_h(
      "mtmd_encode_chunk",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      mtmdContext,
      mtmdInputChunkSegment
    );
  }

  public static MemorySegment mtmd_get_output_embd(MemorySegment mtmdContext) {
    return llama_h(
      "mtmd_get_output_embd",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
  }

  public static MemorySegment mtmd_input_chunks_init() {
    return llama_h("mtmd_input_chunks_init", new Class<?>[] {});
  }

  public static void mtmd_input_chunks_free(MemorySegment chunks) {
    llama_h("mtmd_input_chunks_free", new Class<?>[] { MEM_SEG_CLASS }, chunks);
  }

  public static long mtmd_input_chunks_size(MemorySegment chunks) {
    return llama_h(
      "mtmd_input_chunks_size",
      new Class<?>[] { MEM_SEG_CLASS },
      chunks
    );
  }

  public static MemorySegment mtmd_input_chunks_get(
    MemorySegment chunks,
    long index
  ) {
    return llama_h(
      "mtmd_input_chunks_get",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      chunks,
      index
    );
  }

  public static int mtmd_input_chunk_get_type(MemorySegment chunk) {
    return llama_h(
      "mtmd_input_chunk_get_type",
      new Class<?>[] { MEM_SEG_CLASS },
      chunk
    );
  }

  public static MemorySegment mtmd_input_chunk_get_tokens_text(
    MemorySegment chunk,
    MemorySegment nTokensOutput // This is an output parameter, needs special handling or can be null if not needed
  ) {
    return llama_h(
      "mtmd_input_chunk_get_tokens_text",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      chunk,
      nTokensOutput
    );
  }

  public static MemorySegment mtmd_input_chunk_get_tokens_image(
    MemorySegment chunk
  ) {
    return llama_h(
      "mtmd_input_chunk_get_tokens_image",
      new Class<?>[] { MEM_SEG_CLASS },
      chunk
    );
  }

  public static long mtmd_input_chunk_get_n_tokens(MemorySegment chunk) {
    return llama_h(
      "mtmd_input_chunk_get_n_tokens",
      new Class<?>[] { MEM_SEG_CLASS },
      chunk
    );
  }

  public static MemorySegment mtmd_input_chunk_get_id(MemorySegment chunk) {
    return llama_h(
      "mtmd_input_chunk_get_id",
      new Class<?>[] { MEM_SEG_CLASS },
      chunk
    );
  }

  public static int mtmd_input_chunk_get_n_pos(MemorySegment chunk) {
    return llama_h(
      "mtmd_input_chunk_get_n_pos",
      new Class<?>[] { MEM_SEG_CLASS },
      chunk
    );
  }

  /* mtmd_input_text functions */

  public static MemorySegment mtmd_input_text_allocate(
    SegmentAllocator allocator
  ) {
    return mtmd_input_text(
      "allocate",
      new Class[] { SegmentAllocator.class },
      allocator
    );
  }

  public static void mtmd_input_text_set_text(
    MemorySegment mtmdInputText,
    MemorySegment text
  ) {
    mtmd_input_text(
      "text",
      new Class[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      mtmdInputText,
      text
    );
  }

  public static void mtmd_input_text_set_text_len(
    MemorySegment mtmdInputText,
    long textLen
  ) {
    mtmd_input_text(
      "text_len",
      new Class[] { MEM_SEG_CLASS, long.class },
      mtmdInputText,
      textLen
    );
  }

  public static void mtmd_input_text_set_add_special(
    MemorySegment mtmdInputText,
    boolean addSpecial
  ) {
    mtmd_input_text(
      "add_special",
      new Class[] { MEM_SEG_CLASS, boolean.class },
      mtmdInputText,
      addSpecial
    );
  }

  public static void mtmd_input_text_set_parse_special(
    MemorySegment mtmdInputText,
    boolean parseSpecial
  ) {
    mtmd_input_text(
      "parse_special",
      new Class[] { MEM_SEG_CLASS, boolean.class },
      mtmdInputText,
      parseSpecial
    );
  }

  public static MemorySegment mtmd_bitmap_init(
    int width,
    int height,
    MemorySegment data
  ) {
    return llama_h(
      "mtmd_bitmap_init",
      new Class<?>[] { int.class, int.class, MEM_SEG_CLASS },
      width,
      height,
      data
    );
  }

  public static MemorySegment mtmd_bitmap_init_from_audio(
    long nSamples,
    MemorySegment data
  ) {
    return llama_h(
      "mtmd_bitmap_init_from_audio",
      new Class<?>[] { long.class, MEM_SEG_CLASS },
      nSamples,
      data
    );
  }

  public static void mtmd_bitmap_free(MemorySegment bitmap) {
    llama_h("mtmd_bitmap_free", new Class<?>[] { MEM_SEG_CLASS }, bitmap);
  }

  public static void mtmd_bitmap_set_id(
    MemorySegment bitmap,
    MemorySegment id
  ) {
    llama_h(
      "mtmd_bitmap_set_id",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      bitmap,
      id
    );
  }

  /**
   * Evaluates all multimodal input chunks (text, image, audio) in sequence.
   * This is the top-level native helper that handles everything: text token decoding,
   * image/audio encoding, M-RoPE 2D/1D position computation, non-causal attention,
   * and batch splitting. Matches the exact behavior of the reference llama.cpp server.
   *
   * @param mtmdContext The multimodal context
   * @param llamaContext The llama context
   * @param chunks The tokenized input chunks
   * @param nPast Starting position in the KV cache
   * @param seqId Sequence ID
   * @param nBatch Maximum batch size for decoding
   * @param logitsLast Whether to compute logits for the last token
   * @param newNPast Output parameter — updated position after processing
   * @return 0 on success, non-zero on error
   */
  public static int mtmd_helper_eval_chunks(
    MemorySegment mtmdContext,
    MemorySegment llamaContext,
    MemorySegment chunks,
    int nPast,
    int seqId,
    int nBatch,
    boolean logitsLast,
    MemorySegment newNPast
  ) {
    return llama_h(
      "mtmd_helper_eval_chunks",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        int.class,
        int.class,
        int.class,
        boolean.class,
        MEM_SEG_CLASS,
      },
      mtmdContext,
      llamaContext,
      chunks,
      nPast,
      seqId,
      nBatch,
      logitsLast,
      newNPast
    );
  }

  /**
   * Creates a bitmap from raw encoded image/audio file bytes (PNG, JPEG, WAV, etc.).
   * This delegates to the native stb_image / miniaudio decoders, matching the exact
   * behavior of the reference llama.cpp server's image processing pipeline.
   *
   * @param mtmdContext The multimodal context (needed for audio sample rate detection)
   * @param buf Buffer containing the encoded file bytes
   * @param len Length of the buffer in bytes
   * @return A new mtmd_bitmap pointer, or NULL (address 0) on failure
   */
  public static MemorySegment mtmd_helper_bitmap_init_from_buf(
    SegmentAllocator allocator,
    MemorySegment mtmdContext,
    MemorySegment buf,
    long len,
    boolean placeholder
  ) {
    return mtmd_helper_bitmap_init_from_buf(
      allocator,
      mtmdContext,
      buf,
      len,
      placeholder,
      mtmd_helper_init_opt_default(allocator)
    );
  }

  public static MemorySegment mtmd_helper_bitmap_init_from_buf(
    SegmentAllocator allocator,
    MemorySegment mtmdContext,
    MemorySegment buf,
    long len,
    boolean placeholder,
    MemorySegment opt
  ) {
    return llama_h(
      "mtmd_helper_bitmap_init_from_buf",
      new Class<?>[] {
        SegmentAllocator.class,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        boolean.class,
        MEM_SEG_CLASS,
      },
      allocator,
      mtmdContext,
      buf,
      len,
      placeholder,
      opt
    );
  }

  public static int mtmd_helper_get_media_meta(
    MemorySegment buf,
    long len,
    MemorySegment opt,
    MemorySegment out
  ) {
    return llama_h(
      "mtmd_helper_get_media_meta",
      new Class<?>[] {
        MEM_SEG_CLASS,
        long.class,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
      },
      buf,
      len,
      opt,
      out
    );
  }

  public static MemorySegment mtmd_helper_media_meta_allocate(
    SegmentAllocator allocator
  ) {
    return invoke(
      "mtmd_helper_media_meta",
      "allocate",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static <T> T mtmd_helper_media_meta_field(
    MemorySegment meta,
    String field
  ) {
    return invoke(
      "mtmd_helper_media_meta",
      field,
      new Class<?>[] { MEM_SEG_CLASS },
      meta
    );
  }

  public static MemorySegment mtmd_helper_init_opt_video_params(
    MemorySegment opt
  ) {
    return invoke(
      "mtmd_helper_init_opt",
      "video_params",
      new Class<?>[] { MEM_SEG_CLASS },
      opt
    );
  }

  public static void mtmd_helper_video_init_params_set_fps_target(
    MemorySegment params,
    float fpsTarget
  ) {
    invoke(
      "mtmd_helper_video_init_params",
      "fps_target",
      new Class<?>[] { MEM_SEG_CLASS, float.class },
      params,
      fpsTarget
    );
  }

  public static void mtmd_helper_video_init_params_set_ffmpeg_bin_dir(
    MemorySegment params,
    MemorySegment dir
  ) {
    invoke(
      "mtmd_helper_video_init_params",
      "ffmpeg_bin_dir",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      params,
      dir
    );
  }

  public static void mtmd_helper_video_init_params_set_timestamp_interval_ms(
    MemorySegment params,
    long intervalMs
  ) {
    invoke(
      "mtmd_helper_video_init_params",
      "timestamp_interval_ms",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      params,
      intervalMs
    );
  }

  public static void mtmd_helper_video_init_params_set_no_soundtrack(
    MemorySegment params,
    boolean noSoundtrack
  ) {
    invoke(
      "mtmd_helper_video_init_params",
      "no_soundtrack",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      params,
      noSoundtrack
    );
  }

  public static void mtmd_helper_video_free(MemorySegment video) {
    llama_h("mtmd_helper_video_free", new Class<?>[] { MEM_SEG_CLASS }, video);
  }

  public static MemorySegment mtmd_helper_video_get_info(
    SegmentAllocator allocator,
    MemorySegment video
  ) {
    return llama_h(
      "mtmd_helper_video_get_info",
      new Class<?>[] { SegmentAllocator.class, MEM_SEG_CLASS },
      allocator,
      video
    );
  }

  public static <T> T mtmd_helper_video_info_field(
    MemorySegment info,
    String field
  ) {
    return invoke(
      "mtmd_helper_video_info",
      field,
      new Class<?>[] { MEM_SEG_CLASS },
      info
    );
  }

  public static MemorySegment mtmd_helper_get_capabilities(
    SegmentAllocator allocator,
    MemorySegment model,
    MemorySegment mtmdContext
  ) {
    return llama_h(
      "mtmd_helper_get_capabilities",
      new Class<?>[] { SegmentAllocator.class, MEM_SEG_CLASS, MEM_SEG_CLASS },
      allocator,
      model,
      mtmdContext
    );
  }

  public static boolean mtmd_helper_cap_field(MemorySegment cap, String field) {
    return invoke(
      "mtmd_helper_cap",
      field,
      new Class<?>[] { MEM_SEG_CLASS },
      cap
    );
  }

  public static MemorySegment mtmd_gen_audio_get_info(
    SegmentAllocator allocator,
    MemorySegment mtmdContext
  ) {
    return llama_h(
      "mtmd_gen_audio_get_info",
      new Class<?>[] { SegmentAllocator.class, MEM_SEG_CLASS },
      allocator,
      mtmdContext
    );
  }

  public static int mtmd_gen_audio_info_field(
    MemorySegment info,
    String field
  ) {
    return invoke(
      "mtmd_gen_audio_info",
      field,
      new Class<?>[] { MEM_SEG_CLASS },
      info
    );
  }

  public static String mtmd_gen_audio_voice_name(
    MemorySegment mtmdContext,
    int idx
  ) {
    MemorySegment ptr = llama_h(
      "mtmd_gen_audio_voice_name",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      mtmdContext,
      idx
    );
    if (ptr == null || ptr.address() == 0) {
      return null;
    }
    return ptr.reinterpret(Long.MAX_VALUE).getString(0);
  }

  public static MemorySegment mtmd_gen_audio_get_voice(
    MemorySegment mtmdContext,
    MemorySegment name
  ) {
    return llama_h(
      "mtmd_gen_audio_get_voice",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      mtmdContext,
      name
    );
  }

  public static MemorySegment mtmd_helper_gen_audio_init(
    MemorySegment llamaContext,
    MemorySegment mtmdContext
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_init",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      llamaContext,
      mtmdContext
    );
  }

  public static void mtmd_helper_gen_audio_free(MemorySegment gen) {
    llama_h(
      "mtmd_helper_gen_audio_free",
      new Class<?>[] { MEM_SEG_CLASS },
      gen
    );
  }

  public static void mtmd_helper_gen_audio_reset(MemorySegment gen) {
    llama_h(
      "mtmd_helper_gen_audio_reset",
      new Class<?>[] { MEM_SEG_CLASS },
      gen
    );
  }

  public static MemorySegment mtmd_helper_gen_audio_inp_default(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_inp_default",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static void mtmd_helper_gen_audio_inp_set(
    MemorySegment inp,
    String field,
    Class<?> type,
    Object value
  ) {
    invoke(
      "mtmd_helper_gen_audio_inp",
      field,
      new Class<?>[] { MEM_SEG_CLASS, type },
      inp,
      value
    );
  }

  public static int mtmd_helper_gen_audio_set_input(
    MemorySegment gen,
    MemorySegment inp
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_set_input",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      gen,
      inp
    );
  }

  public static int mtmd_helper_gen_audio_max_frames(MemorySegment gen) {
    return llama_h(
      "mtmd_helper_gen_audio_max_frames",
      new Class<?>[] { MEM_SEG_CLASS },
      gen
    );
  }

  public static int mtmd_helper_gen_audio_step_prompt(
    MemorySegment gen,
    int nBatch
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_step_prompt",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      gen,
      nBatch
    );
  }

  public static int mtmd_helper_gen_audio_step_gen(
    MemorySegment gen,
    int sampled,
    MemorySegment hStateIn,
    MemorySegment hStateOut,
    MemorySegment outStop
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_step_gen",
      new Class<?>[] {
        MEM_SEG_CLASS,
        int.class,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
      },
      gen,
      sampled,
      hStateIn,
      hStateOut,
      outStop
    );
  }

  public static int mtmd_helper_gen_audio_get_output(
    MemorySegment gen,
    MemorySegment outSampleRate,
    MemorySegment outData,
    MemorySegment outDataLen,
    MemorySegment outNSamples
  ) {
    return llama_h(
      "mtmd_helper_gen_audio_get_output",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
      },
      gen,
      outSampleRate,
      outData,
      outDataLen,
      outNSamples
    );
  }

  public static int mtmd_helper_gen_audio_flush(MemorySegment gen) {
    return llama_h(
      "mtmd_helper_gen_audio_flush",
      new Class<?>[] { MEM_SEG_CLASS },
      gen
    );
  }

  public static MemorySegment mtmd_audio_stream_params_default(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "mtmd_audio_stream_params_default",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static void mtmd_audio_stream_params_set_step_ms(
    MemorySegment params,
    int stepMs
  ) {
    invoke(
      "mtmd_audio_stream_params",
      "step_ms",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      params,
      stepMs
    );
  }

  public static int mtmd_audio_stream_params_step_ms(MemorySegment params) {
    return invoke(
      "mtmd_audio_stream_params",
      "step_ms",
      new Class<?>[] { MEM_SEG_CLASS },
      params
    );
  }

  public static MemorySegment mtmd_audio_stream_init(
    MemorySegment mtmdContext,
    MemorySegment params
  ) {
    return llama_h(
      "mtmd_audio_stream_init",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      mtmdContext,
      params
    );
  }

  public static void mtmd_audio_stream_free(MemorySegment stream) {
    llama_h("mtmd_audio_stream_free", new Class<?>[] { MEM_SEG_CLASS }, stream);
  }

  public static int mtmd_audio_stream_push(
    MemorySegment stream,
    MemorySegment samples,
    long nSamples
  ) {
    return llama_h(
      "mtmd_audio_stream_push",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, long.class },
      stream,
      samples,
      nSamples
    );
  }

  public static int mtmd_audio_stream_flush(MemorySegment stream, boolean end) {
    return llama_h(
      "mtmd_audio_stream_flush",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      stream,
      end
    );
  }

  public static int mtmd_audio_stream_step(
    MemorySegment stream,
    int lastToken
  ) {
    return llama_h(
      "mtmd_audio_stream_step",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      stream,
      lastToken
    );
  }

  public static MemorySegment mtmd_audio_stream_get_output_embd(
    MemorySegment stream
  ) {
    return llama_h(
      "mtmd_audio_stream_get_output_embd",
      new Class<?>[] { MEM_SEG_CLASS },
      stream
    );
  }

  public static boolean mtmd_audio_stream_is_seq_start(MemorySegment stream) {
    return llama_h(
      "mtmd_audio_stream_is_seq_start",
      new Class<?>[] { MEM_SEG_CLASS },
      stream
    );
  }

  public static int llama_batch_ext_add_embd(
    MemorySegment batch,
    int seqId,
    MemorySegment embd
  ) {
    return llama_h(
      "llama_batch_ext_add_embd",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS },
      batch,
      seqId,
      embd
    );
  }

  public static void llama_batch_ext_clear(MemorySegment batch) {
    llama_h("llama_batch_ext_clear", new Class<?>[] { MEM_SEG_CLASS }, batch);
  }

  public static MemorySegment llama_embd_allocate(SegmentAllocator allocator) {
    return invoke(
      "llama_embd",
      "allocate",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static void llama_embd_set(
    MemorySegment embd,
    MemorySegment data,
    long nRows,
    long nEmbd
  ) {
    invoke(
      "llama_embd",
      "data",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      embd,
      data
    );
    invoke(
      "llama_embd",
      "n_rows",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      embd,
      nRows
    );
    invoke(
      "llama_embd",
      "n_embd",
      new Class<?>[] { MEM_SEG_CLASS, long.class },
      embd,
      nEmbd
    );
  }

  public static boolean llama_vocab_is_control(MemorySegment vocab, int token) {
    return llama_h(
      "llama_vocab_is_control",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      vocab,
      token
    );
  }

  /** Default {@code mtmd_helper_init_opt} (struct by value) for the bitmap helpers. */
  public static MemorySegment mtmd_helper_init_opt_default(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "mtmd_helper_init_opt_default",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static int mtmd_tokenize(
    MemorySegment mtmdContext,
    MemorySegment outputChunks,
    MemorySegment mtmdInputText,
    MemorySegment bitmapArray,
    long numBitmaps
  ) {
    return llama_h(
      "mtmd_tokenize",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
      },
      mtmdContext,
      outputChunks,
      mtmdInputText,
      bitmapArray,
      numBitmaps
    );
  }

  public static boolean mtmd_decode_use_mrope(MemorySegment mtmdContext) {
    return llama_h(
      "mtmd_decode_use_mrope",
      new Class<?>[] { MEM_SEG_CLASS },
      mtmdContext
    );
  }

  public static boolean mtmd_decode_use_non_causal(
    MemorySegment mtmdContext,
    MemorySegment chunk
  ) {
    return llama_h(
      "mtmd_decode_use_non_causal",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      mtmdContext,
      chunk
    );
  }

  public static void llama_set_causal_attn(
    MemorySegment llamaContext,
    boolean causal
  ) {
    llama_h(
      "llama_set_causal_attn",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      llamaContext,
      causal
    );
  }

  /**
   * Enables or disables embedding extraction on an existing context at runtime.
   * Equivalent to setting {@code embeddings=true} in {@link LlamaContextParams} before
   * context creation, but can be toggled post-creation.
   *
   * @param ctx        The llama context segment
   * @param embeddings {@code true} to activate embedding output
   */
  public static void llama_set_embeddings(
    MemorySegment ctx,
    boolean embeddings
  ) {
    llama_h(
      "llama_set_embeddings",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      ctx,
      embeddings
    );
  }

  /* NextN (MTP) and EAGLE3 layer-input API, public in llama.h since llama.cpp v1.0.0. */

  public static void llama_set_embeddings_nextn(
    MemorySegment ctx,
    boolean value,
    boolean masked
  ) {
    llama_h(
      "llama_set_embeddings_nextn",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class, boolean.class },
      ctx,
      value,
      masked
    );
  }

  public static MemorySegment llama_get_embeddings_nextn(MemorySegment ctx) {
    return llama_h(
      "llama_get_embeddings_nextn",
      new Class<?>[] { MEM_SEG_CLASS },
      ctx
    );
  }

  public static MemorySegment llama_get_embeddings_nextn_ith(
    MemorySegment ctx,
    int i
  ) {
    return llama_h(
      "llama_get_embeddings_nextn_ith",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      ctx,
      i
    );
  }

  public static MemorySegment llama_get_ctx_other(MemorySegment ctx) {
    return llama_h(
      "llama_get_ctx_other",
      new Class<?>[] { MEM_SEG_CLASS },
      ctx
    );
  }

  public static void llama_set_embeddings_layer_inp(
    MemorySegment ctx,
    int layer,
    boolean value
  ) {
    llama_h(
      "llama_set_embeddings_layer_inp",
      new Class<?>[] { MEM_SEG_CLASS, int.class, boolean.class },
      ctx,
      layer,
      value
    );
  }

  public static MemorySegment llama_get_embeddings_layer_inp(
    MemorySegment ctx,
    int layer
  ) {
    return llama_h(
      "llama_get_embeddings_layer_inp",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      ctx,
      layer
    );
  }

  public static MemorySegment llama_model_target_layer_ids(
    MemorySegment model
  ) {
    return llama_h(
      "llama_model_target_layer_ids",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  public static int llama_model_dflash_variant(MemorySegment model) {
    return llama_h(
      "llama_model_dflash_variant",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  public static int llama_model_dflash_selector_top_k(MemorySegment model) {
    return llama_h(
      "llama_model_dflash_selector_top_k",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  public static int llama_model_target_layer_ids_n(MemorySegment model) {
    return llama_h(
      "llama_model_target_layer_ids_n",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Sets the CPU threads of an existing context, from its next decode on.
   *
   * @param ctx           The llama context segment
   * @param nThreads      Threads used to decode a single token
   * @param nThreadsBatch Threads used to decode a batch of more than one token
   */
  public static void llama_set_n_threads(
    MemorySegment ctx,
    int nThreads,
    int nThreadsBatch
  ) {
    llama_h(
      "llama_set_n_threads",
      new Class<?>[] { MEM_SEG_CLASS, int.class, int.class },
      ctx,
      nThreads,
      nThreadsBatch
    );
  }

  /**
   * Returns the active pooling type for the given context.
   * The C function returns the raw {@code llama_pooling_type} enum value (starting at -1),
   * which is mapped back to the Java {@link PoolingType} enum using the same +1 offset
   * used in {@link LlamaContextParams#poolingType()}.
   *
   * @param ctx The llama context segment
   * @return The {@link PoolingType} in use
   */
  public static PoolingType llama_pooling_type(MemorySegment ctx) {
    int raw = llama_h(
      "llama_pooling_type",
      new Class<?>[] { MEM_SEG_CLASS },
      ctx
    );
    return PoolingType.fromOrdinal(raw + 1);
  }

  public static int llama_model_n_embd(MemorySegment model) {
    return llama_h(
      "llama_model_n_embd",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the input embedding dimension for the model.
   * For multimodal models, this may differ from {@link #llama_model_n_embd}
   * as it reflects the mmproj output dimension used for image/audio embeddings.
   */
  public static int llama_model_n_embd_inp(MemorySegment model) {
    return llama_h(
      "llama_model_n_embd_inp",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the output embedding dimension of the model.
   * Use this to size the {@code float[]} buffers when reading embedding vectors via
   * {@link #llama_get_embeddings_ith} or {@link #llama_get_embeddings_seq}.
   * For most models this equals {@link #llama_model_n_embd}, but for classifier /
   * reranker models it may differ.
   *
   * @param model A MemorySegment handle to the loaded llama_model
   * @return The output embedding dimension
   */
  public static int llama_model_n_embd_out(MemorySegment model) {
    return llama_h(
      "llama_model_n_embd_out",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the number of MTP "nextn" prediction layers the model carries
   * ({@code 0} for models without a multi-token-prediction head).
   */
  public static int llama_model_n_layer_nextn(MemorySegment model) {
    return llama_h(
      "llama_model_n_layer_nextn",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the number of classifier output classes for classifier / reranker models.
   * When {@link PoolingType#RANK} is active and this returns {@code 1}, the model is
   * a reranker (single relevance score). When it returns {@code > 1}, the model exposes
   * multiple labelled classes.
   * <p>
   * Behaviour is undefined for non-classifier generative models.
   *
   * @param model A MemorySegment handle to the loaded llama_model
   * @return The number of classifier output classes
   */
  public static int llama_model_n_cls_out(MemorySegment model) {
    return llama_h(
      "llama_model_n_cls_out",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the label string for classifier output index {@code i}.
   * Returns {@code null} if the model does not provide class labels or if {@code i} is
   * out of range.
   *
   * @param arena Used to allocate the temporary C string buffer
   * @param model A MemorySegment handle to the loaded llama_model
   * @param i     The classifier output index (0-based, must be {@code < n_cls_out})
   * @return The label string, or {@code null} if not available
   */
  public static String llama_model_cls_label(
    Arena arena,
    MemorySegment model,
    int i
  ) {
    MemorySegment ptr = llama_h(
      "llama_model_cls_label",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      model,
      i
    );
    if (ptr == null || ptr.address() == 0) {
      return null;
    }
    return ptr.reinterpret(Long.MAX_VALUE).getString(0);
  }

  /**
   * Reads a GGUF metadata value by key name (e.g. {@code "general.architecture"}).
   * The buffer is allocated internally via the provided arena.
   * Returns {@code null} if the key is not present in the model metadata.
   *
   * @param arena Used to allocate the C string buffer
   * @param model A MemorySegment handle to the loaded llama_model
   * @param key   The GGUF metadata key to look up
   * @return The value string, or {@code null} if the key does not exist
   */
  public static String llama_model_meta_val_str(
    Arena arena,
    MemorySegment model,
    String key
  ) {
    MemorySegment buf = arena.allocate(4096);
    int len = llama_h(
      "llama_model_meta_val_str",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
      },
      model,
      arena.allocateFrom(key),
      buf,
      4096L
    );
    return len < 0 ? null : buf.getString(0);
  }

  /**
   * Returns the total number of GGUF metadata key/value pairs stored in the model.
   *
   * @param model A MemorySegment handle to the loaded llama_model
   * @return The number of metadata entries
   */
  public static int llama_model_meta_count(MemorySegment model) {
    return llama_h(
      "llama_model_meta_count",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the metadata key name at index {@code i}.
   * Use together with {@link #llama_model_meta_count} to iterate all metadata entries.
   *
   * @param arena Used to allocate the C string buffer
   * @param model A MemorySegment handle to the loaded llama_model
   * @param i     The metadata entry index (0-based)
   * @return The key string, or {@code null} if {@code i} is out of range
   */
  public static String llama_model_meta_key_by_index(
    Arena arena,
    MemorySegment model,
    int i
  ) {
    MemorySegment buf = arena.allocate(512);
    int len = llama_h(
      "llama_model_meta_key_by_index",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS, long.class },
      model,
      i,
      buf,
      512L
    );
    return len < 0 ? null : buf.getString(0);
  }

  /**
   * Returns the metadata value at index {@code i} as a string.
   * Use together with {@link #llama_model_meta_key_by_index} and
   * {@link #llama_model_meta_count} to iterate all metadata entries.
   *
   * @param arena Used to allocate the C string buffer
   * @param model A MemorySegment handle to the loaded llama_model
   * @param i     The metadata entry index (0-based)
   * @return The value string, or {@code null} if {@code i} is out of range
   */
  public static String llama_model_meta_val_str_by_index(
    Arena arena,
    MemorySegment model,
    int i
  ) {
    MemorySegment buf = arena.allocate(4096);
    int len = llama_h(
      "llama_model_meta_val_str_by_index",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS, long.class },
      model,
      i,
      buf,
      4096L
    );
    return len < 0 ? null : buf.getString(0);
  }

  /**
   * Returns a human-readable description of the model type (architecture, size, etc.).
   * The string is populated by llama.cpp from GGUF metadata.
   *
   * @param arena Used to allocate the C string buffer
   * @param model A MemorySegment handle to the loaded llama_model
   * @return The description string
   */
  public static String llama_model_desc(Arena arena, MemorySegment model) {
    MemorySegment buf = arena.allocate(256);
    llama_h(
      "llama_model_desc",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, long.class },
      model,
      buf,
      256L
    );
    return buf.getString(0);
  }

  /**
   * Returns the total number of parameters in the model in bytes (exact, from GGUF metadata).
   * Use this with a {@code no_alloc=true} load for a zero-weight metadata-only read.
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return The total weight size in bytes.
   */
  public static long llama_model_size(MemorySegment model) {
    return llama_h("llama_model_size", new Class<?>[] { MEM_SEG_CLASS }, model);
  }

  /**
   * Returns the number of transformer layers in the model.
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return The number of layers.
   */
  public static int llama_model_n_layer(MemorySegment model) {
    return llama_h(
      "llama_model_n_layer",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Whether the model is purely recurrent.
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return {@code true} for a recurrent architecture.
   */
  public static boolean llama_model_is_recurrent(MemorySegment model) {
    return llama_h(
      "llama_model_is_recurrent",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Whether the model mixes attention and recurrent layers.
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return {@code true} for a hybrid architecture.
   */
  public static boolean llama_model_is_hybrid(MemorySegment model) {
    return llama_h(
      "llama_model_is_hybrid",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the number of attention heads in the model.
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return The number of attention heads.
   */
  public static int llama_model_n_head(MemorySegment model) {
    return llama_h(
      "llama_model_n_head",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Returns the number of key-value heads in the model (for GQA/MQA models this is
   * smaller than {@link #llama_model_n_head}).
   *
   * @param model A MemorySegment handle to the loaded llama_model.
   * @return The number of KV heads.
   */
  public static int llama_model_n_head_kv(MemorySegment model) {
    return llama_h(
      "llama_model_n_head_kv",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /**
   * Queries free and total memory on a local GGML backend device.
   *
   * @param device A MemorySegment handle to the device (ggml_backend_dev_t).
   * @return An array of two longs: {@code [freeBytes, totalBytes]}.
   */
  public static long[] ggml_backend_dev_memory(
    Arena arena,
    MemorySegment device
  ) {
    var freeSegment = arena.allocate(ValueLayout.JAVA_LONG);
    var totalSegment = arena.allocate(ValueLayout.JAVA_LONG);
    llama_h(
      "ggml_backend_dev_memory",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, MEM_SEG_CLASS },
      device,
      freeSegment,
      totalSegment
    );
    return new long[] {
      freeSegment.get(ValueLayout.JAVA_LONG, 0),
      totalSegment.get(ValueLayout.JAVA_LONG, 0),
    };
  }

  /**
   * Returns the type of a GGML backend device.
   *
   * <ul>
   *   <li>0 = {@code GGML_BACKEND_DEVICE_TYPE_CPU}</li>
   *   <li>1 = {@code GGML_BACKEND_DEVICE_TYPE_GPU}</li>
   *   <li>2 = {@code GGML_BACKEND_DEVICE_TYPE_GPU_UMA} (unified memory, e.g., Apple Silicon)</li>
   * </ul>
   *
   * @param device A MemorySegment handle to the device (ggml_backend_dev_t).
   * @return The device type ordinal.
   */
  public static int ggml_backend_dev_type(MemorySegment device) {
    return llama_h(
      "ggml_backend_dev_type",
      new Class<?>[] { MEM_SEG_CLASS },
      device
    );
  }

  /* Vocab */
  public static MemorySegment llama_model_get_vocab(MemorySegment model) {
    return llama_h(
      "llama_model_get_vocab",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  public static boolean llama_vocab_is_eog(MemorySegment vocab, int tokenId) {
    return llama_h(
      "llama_vocab_is_eog",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      vocab,
      tokenId
    );
  }

  /**
   * Token attribute bitmask ({@code llama_token_attr}). CONTROL (1&lt;&lt;3) and USER_DEFINED
   * (1&lt;&lt;4) are the flags that make a token match when text is tokenized with
   * {@code parse_special}.
   */
  public static int llama_vocab_get_attr(MemorySegment vocab, int tokenId) {
    return llama_h(
      "llama_vocab_get_attr",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      vocab,
      tokenId
    );
  }

  public static int llama_token_to_piece(
    MemorySegment vocab,
    int token,
    MemorySegment buf,
    int length,
    int lstrip,
    boolean special
  ) {
    Class<?>[] parameterTypes = {
      MEM_SEG_CLASS,
      int.class,
      MEM_SEG_CLASS,
      int.class,
      int.class,
      boolean.class,
    };
    return llama_h(
      "llama_token_to_piece",
      parameterTypes,
      vocab,
      token,
      buf,
      length,
      lstrip,
      special
    );
  }

  /* Sampler */

  public static MemorySegment llama_sampler_chain_init(MemorySegment sampler) {
    return llama_h(
      "llama_sampler_chain_init",
      new Class<?>[] { MEM_SEG_CLASS },
      sampler
    );
  }

  public static MemorySegment llama_sampler_chain_default_params(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "llama_sampler_chain_default_params",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static int llama_sampler_sample(
    MemorySegment sampler,
    MemorySegment context,
    int idx
  ) {
    return llama_h(
      "llama_sampler_sample",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, int.class },
      sampler,
      context,
      idx
    );
  }

  public static void llama_sampler_apply(
    MemorySegment sampler,
    MemorySegment curP
  ) {
    llama_h(
      "llama_sampler_apply",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      sampler,
      curP
    );
  }

  public static void llama_sampler_chain_add(
    MemorySegment sampler,
    MemorySegment config
  ) {
    llama_h(
      "llama_sampler_chain_add",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      sampler,
      config
    );
  }

  public static MemorySegment llama_sampler_init_temp(float temperature) {
    return llama_h(
      "llama_sampler_init_temp",
      new Class<?>[] { float.class },
      temperature
    );
  }

  public static MemorySegment llama_sampler_init_greedy() {
    return llama_h("llama_sampler_init_greedy", new Class<?>[] {});
  }

  public static MemorySegment llama_sampler_init_top_k(int topK) {
    return llama_h(
      "llama_sampler_init_top_k",
      new Class<?>[] { int.class },
      topK
    );
  }

  public static MemorySegment llama_sampler_init_top_p(
    float topP,
    long minKeep
  ) {
    return llama_h(
      "llama_sampler_init_top_p",
      new Class<?>[] { float.class, long.class },
      topP,
      minKeep
    );
  }

  public static MemorySegment llama_sampler_init_min_p(
    float minP,
    long minKeep
  ) {
    return llama_h(
      "llama_sampler_init_min_p",
      new Class<?>[] { float.class, long.class },
      minP,
      minKeep
    );
  }

  public static MemorySegment llama_sampler_init_mirostat_v2(
    int seed,
    float tau,
    float eta
  ) {
    return llama_h(
      "llama_sampler_init_mirostat_v2",
      new Class<?>[] { int.class, float.class, float.class },
      seed,
      tau,
      eta
    );
  }

  public static MemorySegment llama_sampler_init_grammar(
    MemorySegment vocab,
    MemorySegment grammar,
    MemorySegment root
  ) {
    return llama_h(
      "llama_sampler_init_grammar",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS, MEM_SEG_CLASS },
      vocab,
      grammar,
      root
    );
  }

  /**
   * Lazy grammar sampler: the grammar stays dormant until one of
   * {@code trigger_patterns} matches from the start of the generated output, or one of
   * {@code trigger_tokens} is sampled. Constrained regions inside otherwise free text —
   * a tool call in the middle of prose — need this; the eager
   * {@link #llama_sampler_init_grammar} would force the whole response to match.
   */
  public static MemorySegment llama_sampler_init_grammar_lazy_patterns(
    MemorySegment vocab,
    MemorySegment grammar,
    MemorySegment root,
    MemorySegment triggerPatterns,
    long numTriggerPatterns,
    MemorySegment triggerTokens,
    long numTriggerTokens
  ) {
    return llama_h(
      "llama_sampler_init_grammar_lazy_patterns",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        MEM_SEG_CLASS,
        long.class,
      },
      vocab,
      grammar,
      root,
      triggerPatterns,
      numTriggerPatterns,
      triggerTokens,
      numTriggerTokens
    );
  }

  public static MemorySegment llama_sampler_init_penalties(
    int nVocab,
    int penaltyLastN,
    float penaltyRepeat,
    float penaltyFreq,
    float penaltyPresent
  ) {
    return llama_h(
      "llama_sampler_init_penalties",
      new Class<?>[] {
        int.class,
        int.class,
        float.class,
        float.class,
        float.class,
      },
      nVocab,
      penaltyLastN,
      penaltyRepeat,
      penaltyFreq,
      penaltyPresent
    );
  }

  public static MemorySegment llama_sampler_init_dist(int seed) {
    return llama_h(
      "llama_sampler_init_dist",
      new Class<?>[] { int.class },
      seed
    );
  }

  /* Context Params */
  public static MemorySegment llama_context_default_params(
    SegmentAllocator allocator
  ) {
    return llama_h(
      "llama_context_default_params",
      new Class<?>[] { SegmentAllocator.class },
      allocator
    );
  }

  public static int n_ctx(MemorySegment contextParams) {
    return llama_context_params(
      "n_ctx",
      new Class<?>[] { MEM_SEG_CLASS },
      contextParams
    );
  }

  public static void n_ctx(MemorySegment segment, int nCtx) {
    llama_context_params(
      "n_ctx",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nCtx
    );
  }

  public static int n_batch(MemorySegment segment) {
    return llama_context_params(
      "n_batch",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_batch(MemorySegment segment, int nBatch) {
    llama_context_params(
      "n_batch",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nBatch
    );
  }

  public static int n_ubatch(MemorySegment segment) {
    return llama_context_params(
      "n_ubatch",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_ubatch(MemorySegment segment, int nUBatch) {
    llama_context_params(
      "n_ubatch",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nUBatch
    );
  }

  public static int n_seq_max(MemorySegment segment) {
    return llama_context_params(
      "n_seq_max",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_seq_max(MemorySegment segment, int nSeqMax) {
    llama_context_params(
      "n_seq_max",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nSeqMax
    );
  }

  public static int n_threads(MemorySegment segment) {
    return llama_context_params(
      "n_threads",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_threads(MemorySegment segment, int nThreads) {
    llama_context_params(
      "n_threads",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nThreads
    );
  }

  public static int n_threads_batch(MemorySegment segment) {
    return llama_context_params(
      "n_threads_batch",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void n_threads_batch(MemorySegment segment, int nThreadBatch) {
    llama_context_params(
      "n_threads_batch",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nThreadBatch
    );
  }

  public static int pooling_type(MemorySegment segment) {
    return llama_context_params(
      "pooling_type",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void pooling_type(MemorySegment segment, int ordinal) {
    llama_context_params(
      "pooling_type",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      ordinal
    );
  }

  public static int attention_type(MemorySegment segment) {
    return llama_context_params(
      "attention_type",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void attention_type(MemorySegment segment, int ordinal) {
    llama_context_params(
      "attention_type",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      ordinal
    );
  }

  public static boolean embeddings(MemorySegment segment) {
    return llama_context_params(
      "embeddings",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void embeddings(MemorySegment segment, boolean embeddings) {
    llama_context_params(
      "embeddings",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      embeddings
    );
  }

  public static boolean offload_kqv(MemorySegment segment) {
    return llama_context_params(
      "offload_kqv",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void offload_kqv(MemorySegment segment, boolean offloadKQV) {
    llama_context_params(
      "offload_kqv",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      offloadKQV
    );
  }

  public static boolean kv_unified(MemorySegment segment) {
    return llama_context_params(
      "kv_unified",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void kv_unified(MemorySegment segment, boolean kvUnified) {
    llama_context_params(
      "kv_unified",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      kvUnified
    );
  }

  public static int flash_attn_type(MemorySegment segment) {
    return llama_context_params(
      "flash_attn_type",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void flash_attn_type(MemorySegment segment, int flashAttnType) {
    llama_context_params(
      "flash_attn_type",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      flashAttnType
    );
  }

  /** KV cache data type (ggml_type) for the K cache. */
  public static int type_k(MemorySegment segment) {
    return llama_context_params(
      "type_k",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void type_k(MemorySegment segment, int typeK) {
    llama_context_params(
      "type_k",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      typeK
    );
  }

  /** KV cache data type (ggml_type) for the V cache. */
  public static int type_v(MemorySegment segment) {
    return llama_context_params(
      "type_v",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void type_v(MemorySegment segment, int typeV) {
    llama_context_params(
      "type_v",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      typeV
    );
  }

  public static boolean no_perf(MemorySegment segment) {
    return llama_context_params(
      "no_perf",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void no_perf(MemorySegment segment, boolean noPerf) {
    llama_context_params(
      "no_perf",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      noPerf
    );
  }

  /* Context */
  public static MemorySegment llama_init_from_model(
    MemorySegment model,
    MemorySegment params
  ) {
    return llama_h(
      "llama_init_from_model",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      model,
      params
    );
  }

  /* Logits */

  /**
   * Returns the logit vector for the i-th output token in the last decoded batch.
   * The returned MemorySegment points to n_vocab floats in native memory.
   * The token must have been added to the batch with {@code logits=true}.
   *
   * @param ctx The llama context
   * @param i   The index into the batch output (0 for single-token batches)
   * @return A MemorySegment pointing to n_vocab floats, or NULL on error
   */
  public static MemorySegment llama_get_logits_ith(MemorySegment ctx, int i) {
    return llama_h(
      "llama_get_logits_ith",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      ctx,
      i
    );
  }

  /**
   * Returns a pointer to the embedding vector for the i-th token in the last decoded batch.
   * The segment points to {@code n_embd_out} contiguous floats in native memory.
   * Negative indices count from the end ({@code -1} = last token).
   * <p>
   * The token must have been added to the batch with {@code logits=true}, and the context
   * must have been created with {@code embeddings=true} in {@link LlamaContextParams}.
   * Returns {@code NULL} for invalid indices.
   *
   * @param ctx The llama context segment
   * @param i   Batch output index (negative counts from end)
   * @return A MemorySegment pointing to n_embd_out floats, or NULL on error
   */
  public static MemorySegment llama_get_embeddings_ith(
    MemorySegment ctx,
    int i
  ) {
    return llama_h(
      "llama_get_embeddings_ith",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      ctx,
      i
    );
  }

  /**
   * Returns a pointer to the pooled embedding vector for the given sequence.
   * The segment points to {@code n_embd_out} contiguous floats in native memory.
   * <p>
   * Returns {@code NULL} when {@code pooling_type == NONE}.
   * When {@code pooling_type == RANK}, returns {@code float[n_cls_out]} containing
   * the reranker relevance score(s) for the sequence.
   *
   * @param ctx   The llama context segment
   * @param seqId The sequence id
   * @return A MemorySegment pointing to n_embd_out (or n_cls_out for RANK) floats,
   *         or NULL if pooling is disabled
   */
  public static MemorySegment llama_get_embeddings_seq(
    MemorySegment ctx,
    int seqId
  ) {
    return llama_h(
      "llama_get_embeddings_seq",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      ctx,
      seqId
    );
  }

  /**
   * Returns the total number of tokens in the vocabulary.
   *
   * @param vocab The llama vocab
   * @return The vocabulary size
   */
  public static int llama_vocab_n_tokens(MemorySegment vocab) {
    return llama_h(
      "llama_vocab_n_tokens",
      new Class<?>[] { MEM_SEG_CLASS },
      vocab
    );
  }

  /**
   * Returns the effective context size (post-substitution if the input was 0).
   */
  public static int llama_n_ctx(MemorySegment ctx) {
    return llama_h("llama_n_ctx", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  /** Returns the threads used to decode a single token. */
  public static int llama_n_threads(MemorySegment ctx) {
    return llama_h("llama_n_threads", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  /** Returns the threads used to decode a batch of more than one token. */
  public static int llama_n_threads_batch(MemorySegment ctx) {
    return llama_h(
      "llama_n_threads_batch",
      new Class<?>[] { MEM_SEG_CLASS },
      ctx
    );
  }

  /** Returns the effective logical batch size. */
  public static int llama_n_batch(MemorySegment ctx) {
    return llama_h("llama_n_batch", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  /** Returns the effective physical (micro) batch size. */
  public static int llama_n_ubatch(MemorySegment ctx) {
    return llama_h("llama_n_ubatch", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  /** Returns the effective maximum number of sequences. */
  public static int llama_n_seq_max(MemorySegment ctx) {
    return llama_h("llama_n_seq_max", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  /**
   * Returns the model's trained context length (GGUF {@code {arch}.context_length}).
   */
  public static int llama_model_n_ctx_train(MemorySegment model) {
    return llama_h(
      "llama_model_n_ctx_train",
      new Class<?>[] { MEM_SEG_CLASS },
      model
    );
  }

  /* Memory */

  public static MemorySegment llama_get_memory(MemorySegment ctx) {
    return llama_h("llama_get_memory", new Class<?>[] { MEM_SEG_CLASS }, ctx);
  }

  public static int llama_memory_seq_pos_max(MemorySegment memory, int seq_id) {
    return llama_h(
      "llama_memory_seq_pos_max",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      memory,
      seq_id
    );
  }

  public static int llama_memory_seq_pos_min(MemorySegment memory, int seq_id) {
    return llama_h(
      "llama_memory_seq_pos_min",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      memory,
      seq_id
    );
  }

  public static void llama_memory_clear(MemorySegment memory, boolean data) {
    llama_h(
      "llama_memory_clear",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      memory,
      data
    );
  }

  public static boolean llama_memory_seq_rm(
    MemorySegment memory,
    int seqId,
    int p0,
    int p1
  ) {
    return llama_h(
      "llama_memory_seq_rm",
      new Class<?>[] { MEM_SEG_CLASS, int.class, int.class, int.class },
      memory,
      seqId,
      p0,
      p1
    );
  }

  /**
   * Size in bytes of the serialized state of one sequence.
   *
   * @param ctx   A MemorySegment handle to the llama_context.
   * @param seqId The sequence id.
   * @param flags {@code llama_state_seq_flags}, e.g. {@code LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY}.
   * @return The size in bytes, {@code 0} on failure.
   */
  public static long llama_state_seq_get_size_ext(
    MemorySegment ctx,
    int seqId,
    int flags
  ) {
    return llama_h(
      "llama_state_seq_get_size_ext",
      new Class<?>[] { MEM_SEG_CLASS, int.class, int.class },
      ctx,
      seqId,
      flags
    );
  }

  /**
   * Serializes the state of one sequence into {@code dst}.
   *
   * @param ctx   A MemorySegment handle to the llama_context.
   * @param dst   Destination buffer of at least {@code size} bytes.
   * @param size  Capacity of {@code dst}.
   * @param seqId The sequence id.
   * @param flags {@code llama_state_seq_flags}.
   * @return Bytes written, {@code 0} on failure.
   */
  public static long llama_state_seq_get_data_ext(
    MemorySegment ctx,
    MemorySegment dst,
    long size,
    int seqId,
    int flags
  ) {
    return llama_h(
      "llama_state_seq_get_data_ext",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        int.class,
        int.class,
      },
      ctx,
      dst,
      size,
      seqId,
      flags
    );
  }

  /**
   * Restores the state of one sequence from a buffer filled by
   * {@link #llama_state_seq_get_data_ext}.
   *
   * @param ctx       A MemorySegment handle to the llama_context.
   * @param src       Source buffer.
   * @param size      Size of {@code src}.
   * @param destSeqId The sequence id to restore into.
   * @param flags     {@code llama_state_seq_flags}, the same as when the state was saved.
   * @return Bytes read, {@code 0} on failure.
   */
  public static long llama_state_seq_set_data_ext(
    MemorySegment ctx,
    MemorySegment src,
    long size,
    int destSeqId,
    int flags
  ) {
    return llama_h(
      "llama_state_seq_set_data_ext",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        int.class,
        int.class,
      },
      ctx,
      src,
      size,
      destSeqId,
      flags
    );
  }

  public static void llama_memory_seq_cp(
    MemorySegment memory,
    int seqIdSrc,
    int seqIdDst,
    int p0,
    int p1
  ) {
    llama_h(
      "llama_memory_seq_cp",
      new Class<?>[] {
        MEM_SEG_CLASS,
        int.class,
        int.class,
        int.class,
        int.class,
      },
      memory,
      seqIdSrc,
      seqIdDst,
      p0,
      p1
    );
  }

  public static void llama_memory_seq_keep(MemorySegment memory, int seqId) {
    llama_h(
      "llama_memory_seq_keep",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      memory,
      seqId
    );
  }

  public static void llama_memory_seq_add(
    MemorySegment memory,
    int seqId,
    int p0,
    int p1,
    int delta
  ) {
    llama_h(
      "llama_memory_seq_add",
      new Class<?>[] {
        MEM_SEG_CLASS,
        int.class,
        int.class,
        int.class,
        int.class,
      },
      memory,
      seqId,
      p0,
      p1,
      delta
    );
  }

  public static void llama_memory_seq_div(
    MemorySegment memory,
    int seqId,
    int p0,
    int p1,
    int d
  ) {
    llama_h(
      "llama_memory_seq_div",
      new Class<?>[] {
        MEM_SEG_CLASS,
        int.class,
        int.class,
        int.class,
        int.class,
      },
      memory,
      seqId,
      p0,
      p1,
      d
    );
  }

  /* Vocab — special tokens */

  public static int llama_vocab_bos(MemorySegment vocab) {
    return llama_h("llama_vocab_bos", new Class<?>[] { MEM_SEG_CLASS }, vocab);
  }

  public static int llama_vocab_eos(MemorySegment vocab) {
    return llama_h("llama_vocab_eos", new Class<?>[] { MEM_SEG_CLASS }, vocab);
  }

  public static int llama_vocab_sep(MemorySegment vocab) {
    return llama_h("llama_vocab_sep", new Class<?>[] { MEM_SEG_CLASS }, vocab);
  }

  public static boolean llama_vocab_get_add_bos(MemorySegment vocab) {
    return llama_h(
      "llama_vocab_get_add_bos",
      new Class<?>[] { MEM_SEG_CLASS },
      vocab
    );
  }

  public static boolean llama_vocab_get_add_eos(MemorySegment vocab) {
    return llama_h(
      "llama_vocab_get_add_eos",
      new Class<?>[] { MEM_SEG_CLASS },
      vocab
    );
  }

  public static boolean llama_vocab_get_add_sep(MemorySegment vocab) {
    return llama_h(
      "llama_vocab_get_add_sep",
      new Class<?>[] { MEM_SEG_CLASS },
      vocab
    );
  }

  public static int llama_vocab_mask(MemorySegment vocab) {
    return llama_h("llama_vocab_mask", new Class<?>[] { MEM_SEG_CLASS }, vocab);
  }

  /* Extended batch (llama_batch_ext) */

  /** A new extended batch sized for the context, or NULL on error. */
  public static MemorySegment llama_batch_ext_init(MemorySegment ctx) {
    return llama_h(
      "llama_batch_ext_init",
      new Class<?>[] { MEM_SEG_CLASS },
      ctx
    );
  }

  public static void llama_batch_ext_free(MemorySegment batch) {
    llama_h("llama_batch_ext_free", new Class<?>[] { MEM_SEG_CLASS }, batch);
  }

  /** Adds a token to the batch; returns its batch index, or a negative error code. */
  public static int llama_batch_ext_add_token(
    MemorySegment batch,
    int seqId,
    int token
  ) {
    return llama_h(
      "llama_batch_ext_add_token",
      new Class<?>[] { MEM_SEG_CLASS, int.class, int.class },
      batch,
      seqId,
      token
    );
  }

  /** Sets the position of entry {@code idx}; {@code pos} points to one llama_pos per dimension. */
  public static boolean llama_batch_ext_set_pos(
    MemorySegment batch,
    int idx,
    MemorySegment pos
  ) {
    return llama_h(
      "llama_batch_ext_set_pos",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS },
      batch,
      idx,
      pos
    );
  }

  public static boolean llama_batch_ext_set_output_embd(
    MemorySegment batch,
    int idx,
    boolean value
  ) {
    return llama_h(
      "llama_batch_ext_set_output_embd",
      new Class<?>[] { MEM_SEG_CLASS, int.class, boolean.class },
      batch,
      idx,
      value
    );
  }

  public static boolean llama_batch_ext_set_output_logits(
    MemorySegment batch,
    int idx,
    boolean value
  ) {
    return llama_h(
      "llama_batch_ext_set_output_logits",
      new Class<?>[] { MEM_SEG_CLASS, int.class, boolean.class },
      batch,
      idx,
      value
    );
  }

  /**
   * Sets the state embedding of entry {@code idx}, the hidden state carried over from a previous
   * stage; false if the context takes none.
   */
  public static boolean llama_batch_ext_set_embd_state(
    MemorySegment batch,
    int idx,
    MemorySegment embd
  ) {
    return llama_h(
      "llama_batch_ext_set_embd_state",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS },
      batch,
      idx,
      embd
    );
  }

  /** {@code llama_process_type}: {@code LLAMA_PROCESS_TYPE_DECODE}. */
  public static final int LLAMA_PROCESS_TYPE_DECODE = 1;

  /** Evaluates an extended batch; return values are the same as llama_decode(). */
  public static int llama_process(
    MemorySegment ctx,
    int type,
    MemorySegment batch
  ) {
    return llama_h(
      "llama_process",
      new Class<?>[] { MEM_SEG_CLASS, int.class, MEM_SEG_CLASS },
      ctx,
      type,
      batch
    );
  }

  public static MemorySegment llama_vocab_get_text(
    MemorySegment vocab,
    int token
  ) {
    return llama_h(
      "llama_vocab_get_text",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      vocab,
      token
    );
  }

  /* Chat Template */
  public static MemorySegment llama_model_chat_template(
    MemorySegment model,
    MemorySegment name
  ) {
    return llama_h(
      "llama_model_chat_template",
      new Class<?>[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      model,
      name
    );
  }

  public static int llama_chat_apply_template(
    MemorySegment tmpl,
    MemorySegment chat,
    long n_msg,
    boolean add_ass,
    MemorySegment buf,
    int length
  ) {
    return llama_h(
      "llama_chat_apply_template",
      new Class<?>[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        long.class,
        boolean.class,
        MEM_SEG_CLASS,
        int.class,
      },
      tmpl,
      chat,
      n_msg,
      add_ass,
      buf,
      length
    );
  }

  /* Chat Message */
  public static MemorySegment llama_chat_message_allocate(
    SegmentAllocator allocator
  ) {
    return llama_chat_message(
      "allocate",
      new Class[] { SegmentAllocator.class },
      allocator
    );
  }

  public static MemorySegment llama_chat_message_allocateArray(
    long size,
    SegmentAllocator allocator
  ) {
    return llama_chat_message(
      "allocateArray",
      new Class[] { long.class, SegmentAllocator.class },
      size,
      allocator
    );
  }

  public static MemorySegment llama_chat_message_role(MemorySegment segment) {
    return llama_chat_message("role", new Class[] { MEM_SEG_CLASS }, segment);
  }

  public static void llama_chat_message_role(
    MemorySegment message,
    MemorySegment role
  ) {
    llama_chat_message(
      "role",
      new Class[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      message,
      role
    );
  }

  public static MemorySegment llama_chat_message_content(
    MemorySegment segment
  ) {
    return llama_chat_message(
      "content",
      new Class[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void llama_chat_message_content(
    MemorySegment message,
    MemorySegment content
  ) {
    llama_chat_message(
      "content",
      new Class[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      message,
      content
    );
  }

  public static long llama_chat_message_sizeof() {
    return llama_chat_message("sizeof", new Class[] {});
  }

  /* Tokenizer */
  public static int llama_tokenize(
    MemorySegment vocab,
    MemorySegment text,
    int text_len,
    MemorySegment tokens,
    int n_tokens_max,
    boolean add_special,
    boolean parse_special
  ) {
    return llama_h(
      "llama_tokenize",
      new Class[] {
        MEM_SEG_CLASS,
        MEM_SEG_CLASS,
        int.class,
        MEM_SEG_CLASS,
        int.class,
        boolean.class,
        boolean.class,
      },
      vocab,
      text,
      text_len,
      tokens,
      n_tokens_max,
      add_special,
      parse_special
    );
  }

  /* Batch */
  public static MemorySegment llama_batch_get_one(
    SegmentAllocator allocator,
    MemorySegment segment,
    int size
  ) {
    return llama_h(
      "llama_batch_get_one",
      new Class[] { SegmentAllocator.class, MEM_SEG_CLASS, int.class },
      allocator,
      segment,
      size
    );
  }

  public static MemorySegment llama_batch_init(
    SegmentAllocator allocator,
    int nTokens,
    int embd,
    int nSeqMax
  ) {
    return llama_h(
      "llama_batch_init",
      new Class[] { SegmentAllocator.class, int.class, int.class, int.class },
      allocator,
      nTokens,
      embd,
      nSeqMax
    );
  }

  /**
   * Adds a single token to a batch using cached field references.
   * This optimized version eliminates 5 reflection calls per token by using a pre-computed cache.
   *
   * @param batch The llama_batch MemorySegment
   * @param token The token ID to add
   * @param pos The position in the sequence
   * @param seqIds The sequence IDs
   * @param logits Whether to request logits for this token
   * @param cache The pre-computed batch field cache (created once, reused for all tokens)
   */
  public static void llama_batch_add(
    MemorySegment batch,
    int token,
    int pos,
    java.util.List<Integer> seqIds,
    boolean logits,
    BatchFieldCache cache
  ) {
    // Use cached field references (zero reflection!)
    MemorySegment tokens = cache.getTokens();
    MemorySegment positions = cache.getPositions();
    MemorySegment nSeqId = cache.getNSeqId();
    MemorySegment seqIdPtr = cache.getSeqIdPtr();
    MemorySegment logitsPtr = cache.getLogitsPtr();

    int nTokens = llama_batch_n_tokens(batch);

    // Set token
    tokens.setAtIndex(ValueLayout.JAVA_INT, nTokens, token);
    // Set position
    positions.setAtIndex(ValueLayout.JAVA_INT, nTokens, pos);
    // Set number of sequence IDs
    nSeqId.setAtIndex(ValueLayout.JAVA_INT, nTokens, seqIds.size());

    // Set sequence IDs
    // Get the pointer to the array of seq_ids for this token position
    // The pointer needs to be reinterpreted with the correct size (seqIds.size() * sizeof(int))
    MemorySegment seqIdArray = seqIdPtr
      .getAtIndex(ValueLayout.ADDRESS, nTokens)
      .reinterpret((long) seqIds.size() * Integer.BYTES);
    for (int i = 0; i < seqIds.size(); i++) {
      seqIdArray.setAtIndex(ValueLayout.JAVA_INT, i, seqIds.get(i));
    }

    // Set logits flag
    logitsPtr.setAtIndex(
      ValueLayout.JAVA_BYTE,
      nTokens,
      logits ? (byte) 1 : (byte) 0
    );

    // Increment n_tokens
    invoke(
      "llama_batch",
      "n_tokens",
      new Class[] { MEM_SEG_CLASS, int.class },
      batch,
      nTokens + 1
    );
  }

  /**
   * Legacy method for backward compatibility. Creates a cache internally.
   * For better performance, prefer the version that accepts a BatchFieldCache.
   *
   * @deprecated Use {@link #llama_batch_add(MemorySegment, int, int, List, boolean, BatchFieldCache)}
   *             which allows cache reuse across multiple token additions.
   */
  @Deprecated
  public static void llama_batch_add(
    MemorySegment batch,
    int token,
    int pos,
    java.util.List<Integer> seqIds,
    boolean logits
  ) {
    // Create a temporary cache for this single call (inefficient!)
    // This exists only for backward compatibility
    BatchFieldCache cache = new BatchFieldCache(batch);
    llama_batch_add(batch, token, pos, seqIds, logits, cache);
  }

  /**
   * Adds multiple embedding tokens to a batch using cached field references.
   * Optimized for image/audio embeddings which often have many tokens.
   *
   * @param batch The llama_batch MemorySegment
   * @param embd The embedding MemorySegment
   * @param pos The starting position in the sequence
   * @param seqIds The sequence IDs
   * @param logits Whether to request logits for the last token
   * @param nTokensToAdd Number of embedding tokens to add
   * @param cache The pre-computed batch field cache
   */
  public static void llama_batch_add(
    MemorySegment batch,
    MemorySegment embd,
    int pos,
    List<Integer> seqIds,
    boolean logits,
    int nTokensToAdd,
    BatchFieldCache cache
  ) {
    // Use cached field references (zero reflection!)
    MemorySegment embds = cache.getLogitsPtr(); // reuse cache method (embd field)
    // Actually, we need to get embds through invoke since it's not in the standard cache
    // For now, we'll use invoke but cache it locally
    MemorySegment embeddings = invoke(
      "llama_batch",
      "embd",
      new Class[] { MEM_SEG_CLASS },
      batch
    );

    MemorySegment positions = cache.getPositions();
    MemorySegment nSeqId = cache.getNSeqId();
    MemorySegment seqIdPtr = cache.getSeqIdPtr();
    MemorySegment logitsPtr = cache.getLogitsPtr();
    int nTokens = llama_batch_n_tokens(batch);

    // Copy embedding data
    MemorySegment.copy(
      embd,
      0,
      embeddings,
      (long) nTokens * embd.byteSize(),
      embd.byteSize()
    );

    // Pre-convert seqIds to array for faster access
    int[] seqIdsArray = seqIds.stream().mapToInt(Integer::intValue).toArray();
    int seqIdsSize = seqIdsArray.length;

    // Pre-compute last token index to avoid repeated calculation
    int lastTokenIdx = nTokensToAdd - 1;

    for (int i = 0; i < nTokensToAdd; i++) {
      int tokenPos = nTokens + i;

      // Set position
      positions.setAtIndex(ValueLayout.JAVA_INT, tokenPos, pos + i);
      // Set number of sequence IDs
      nSeqId.setAtIndex(ValueLayout.JAVA_INT, tokenPos, seqIdsSize);

      // Set sequence IDs (cached array access)
      MemorySegment seqIdArray = seqIdPtr
        .getAtIndex(ValueLayout.ADDRESS, tokenPos)
        .reinterpret((long) seqIdsSize * Integer.BYTES);
      for (int j = 0; j < seqIdsSize; j++) {
        seqIdArray.setAtIndex(ValueLayout.JAVA_INT, j, seqIdsArray[j]);
      }

      // Set logits flag (only for last token if requested)
      logitsPtr.setAtIndex(
        ValueLayout.JAVA_BYTE,
        tokenPos,
        (logits && i == lastTokenIdx) ? (byte) 1 : (byte) 0
      );
    }

    // Increment n_tokens
    invoke(
      "llama_batch",
      "n_tokens",
      new Class[] { MEM_SEG_CLASS, int.class },
      batch,
      nTokens + nTokensToAdd
    );
  }

  /**
   * Legacy method for backward compatibility. Creates a cache internally.
   * For better performance, prefer the version that accepts a BatchFieldCache.
   *
   * @deprecated Use {@link #llama_batch_add(MemorySegment, MemorySegment, int, List, boolean, int, BatchFieldCache)}
   */
  @Deprecated
  public static void llama_batch_add(
    MemorySegment batch,
    MemorySegment embd,
    int pos,
    List<Integer> seqIds,
    boolean logits,
    int n_tokens_to_add
  ) {
    // Create a temporary cache for this single call (inefficient!)
    BatchFieldCache cache = new BatchFieldCache(batch);
    llama_batch_add(batch, embd, pos, seqIds, logits, n_tokens_to_add, cache);
  }

  public static void llama_batch_clear(MemorySegment batch) {
    invoke(
      "llama_batch",
      "n_tokens",
      new Class[] { MEM_SEG_CLASS, int.class },
      batch,
      0
    );
  }

  public static int llama_batch_n_tokens(MemorySegment batch) {
    return invoke(
      "llama_batch",
      "n_tokens",
      new Class[] { MEM_SEG_CLASS },
      batch
    );
  }

  public static int llama_decode(MemorySegment context, MemorySegment batch) {
    return llama_h(
      "llama_decode",
      new Class[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      context,
      batch
    );
  }

  public static int llama_encode(MemorySegment context, MemorySegment batch) {
    return llama_h(
      "llama_encode",
      new Class[] { MEM_SEG_CLASS, MEM_SEG_CLASS },
      context,
      batch
    );
  }

  /* Free Memory */
  public static void llama_batch_free(LlamaBatch batch) {
    llama_h("llama_batch_free", new Class[] { MEM_SEG_CLASS }, batch.segment);
  }

  public static void llama_free(LlamaContext context) {
    llama_h("llama_free", new Class[] { MEM_SEG_CLASS }, context.segment);
  }

  public static void llama_sampler_free(LlamaSampler sampler) {
    llama_h(
      "llama_sampler_free",
      new Class[] { MEM_SEG_CLASS },
      sampler.segment
    );
  }

  public static void llama_model_free(LlamaModel model) {
    llama_h("llama_model_free", new Class[] { MEM_SEG_CLASS }, model.segment);
  }

  public static void llama_adapter_lora_free(LlamaLoraAdapter adapter) {
    llama_h(
      "llama_adapter_lora_free",
      new Class[] { MEM_SEG_CLASS },
      adapter.segment
    );
  }

  /* Utils */

  public static boolean llama_supports_gpu_offload() {
    return llama_h("llama_supports_gpu_offload", new Class[] {});
  }

  /* Performance */

  public static MemorySegment llama_perf_context(
    SegmentAllocator allocator,
    MemorySegment ctx
  ) {
    return llama_h(
      "llama_perf_context",
      new Class[] { SegmentAllocator.class, MEM_SEG_CLASS },
      allocator,
      ctx
    );
  }

  public static MemorySegment llama_perf_sampler(
    SegmentAllocator allocator,
    MemorySegment sampler
  ) {
    return llama_h(
      "llama_perf_sampler",
      new Class[] { SegmentAllocator.class, MEM_SEG_CLASS },
      allocator,
      sampler
    );
  }

  public static double llama_perf_context_t_start_ms(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "t_start_ms",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static double llama_perf_context_t_load_ms(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "t_load_ms",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static double llama_perf_context_t_p_eval_ms(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "t_p_eval_ms",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static double llama_perf_context_t_eval_ms(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "t_eval_ms",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_context_n_p_eval(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "n_p_eval",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_context_n_eval(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "n_eval",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_context_n_reused(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "n_reused",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_context_n_reallocs_same(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "n_reallocs_same",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_context_n_reallocs_diff(MemorySegment perfData) {
    return invoke(
      "llama_perf_context_data",
      "n_reallocs_diff",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static double llama_perf_sampler_t_sample_ms(MemorySegment perfData) {
    return invoke(
      "llama_perf_sampler_data",
      "t_sample_ms",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  public static int llama_perf_sampler_n_sample(MemorySegment perfData) {
    return invoke(
      "llama_perf_sampler_data",
      "n_sample",
      new Class[] { MEM_SEG_CLASS },
      perfData
    );
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific llama_h class.
   *
   * @param methodName      The name of the method to invoke.
   * @param parameterTypes  An array of Class objects representing the parameter types of the method.
   * @param args            The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException    If the runtime is unknown or if reflection fails.
   */
  public static <T> T llama_h(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("llama_h", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific llama_model_params class.
   *
   * @param methodName      The name of the method to invoke.
   * @param parameterTypes  An array of Class objects representing the parameter types of the method.
   * @param args            The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException    If the runtime is unknown or if reflection fails.
   */
  public static <T> T llama_model_params(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("llama_model_params", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific llama_context_params class.
   *
   * @param methodName      The name of the method to invoke.
   * @param parameterTypes  An array of Class objects representing the parameter types of the method.
   * @param args            The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException    If the runtime is unknown or if reflection fails.
   */
  public static <T> T llama_context_params(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("llama_context_params", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific llama_chat_message class.
   *
   * @param methodName      The name of the method to invoke.
   * @param parameterTypes  An array of Class objects representing the parameter types of the method.
   * @param args            The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException    If the runtime is unknown or if reflection fails.
   */
  public static <T> T llama_chat_message(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("llama_chat_message", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific mtmd_context_params class.
   *
   * @param methodName The name of the method to invoke.
   * @param parameterTypes An array of Class objects representing the parameter types of the method.
   * @param args The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException If the runtime is unknown or if reflection fails.
   */
  public static <T> T mtmd_context_params(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("mtmd_context_params", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific mtmd_input_text class.
   *
   * @param methodName The name of the method to invoke.
   * @param parameterTypes An array of Class objects representing the parameter types of the method.
   * @param args The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException If the runtime is unknown or if reflection fails.
   */
  public static <T> T mtmd_input_text(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("mtmd_input_text", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific mtmd_input_chunk class.
   *
   * @param methodName The name of the method to invoke.
   * @param parameterTypes An array of Class objects representing the parameter types of the method.
   * @param args The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException If the runtime is unknown or if reflection fails.
   */
  public static <T> T mtmd_input_chunk(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("mtmd_input_chunk", methodName, parameterTypes, args);
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific mtmd_input_chunks class.
   *
   * @param methodName The name of the method to invoke.
   * @param parameterTypes An array of Class objects representing the parameter types of the method.
   * @param args The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException If the runtime is unknown or if reflection fails.
   */
  public static <T> T mtmd_input_chunks(
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    return invoke("mtmd_input_chunks", methodName, parameterTypes, args);
  }

  public static boolean mtmd_context_params_use_gpu(MemorySegment segment) {
    return (boolean) mtmd_context_params(
      "use_gpu",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_use_gpu(
    MemorySegment segment,
    boolean useGpu
  ) {
    mtmd_context_params(
      "use_gpu",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      useGpu
    );
  }

  public static boolean mtmd_context_params_print_timings(
    MemorySegment segment
  ) {
    return (boolean) mtmd_context_params(
      "print_timings",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_print_timings(
    MemorySegment segment,
    boolean printTimings
  ) {
    mtmd_context_params(
      "print_timings",
      new Class<?>[] { MEM_SEG_CLASS, boolean.class },
      segment,
      printTimings
    );
  }

  public static int mtmd_context_params_n_threads(MemorySegment segment) {
    return mtmd_context_params(
      "n_threads",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_n_threads(
    MemorySegment segment,
    int nThreads
  ) {
    mtmd_context_params(
      "n_threads",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      nThreads
    );
  }

  public static MemorySegment mtmd_context_params_media_marker(
    MemorySegment segment
  ) {
    return mtmd_context_params(
      "media_marker",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_media_marker(
    MemorySegment segment,
    MemorySegment mediaMarker
  ) {
    mtmd_context_params(
      "media_marker",
      new Class<?>[] { MEM_SEG_CLASS, MemorySegment.class },
      segment,
      mediaMarker
    );
  }

  public static int mtmd_context_params_flash_attn_type(MemorySegment segment) {
    return (int) mtmd_context_params(
      "flash_attn_type",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_flash_attn_type(
    MemorySegment segment,
    int flashAttnType
  ) {
    mtmd_context_params(
      "flash_attn_type",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      flashAttnType
    );
  }

  public static int mtmd_context_params_image_min_tokens(
    MemorySegment segment
  ) {
    return (int) mtmd_context_params(
      "image_min_tokens",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_image_min_tokens(
    MemorySegment segment,
    int imageMinTokens
  ) {
    mtmd_context_params(
      "image_min_tokens",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      imageMinTokens
    );
  }

  public static int mtmd_context_params_image_max_tokens(
    MemorySegment segment
  ) {
    return mtmd_context_params(
      "image_max_tokens",
      new Class<?>[] { MEM_SEG_CLASS },
      segment
    );
  }

  public static void mtmd_context_params_image_max_tokens(
    MemorySegment segment,
    int imageMaxTokens
  ) {
    mtmd_context_params(
      "image_max_tokens",
      new Class<?>[] { MEM_SEG_CLASS, int.class },
      segment,
      imageMaxTokens
    );
  }

  /**
   * Dynamically invokes a static method on the correct platform-specific class.
   *
   * @param classNameSuffix The suffix of the class name (e.g., "llama_h", "llama_model_params").
   * @param methodName      The name of the method to invoke.
   * @param parameterTypes  An array of Class objects representing the parameter types of the method.
   * @param args            The arguments to pass to the method.
   * @return The result of the method invocation.
   * @throws IllegalStateException    If the runtime is unknown or if reflection fails.
   */
  public static <T> T invoke(
    String classNameSuffix,
    String methodName,
    Class<?>[] parameterTypes,
    Object... args
  ) {
    try {
      MethodKey key = new MethodKey(
        classNameSuffix,
        methodName,
        parameterTypes
      );
      Method method = METHOD_CACHE.get(key);
      if (method == null) {
        // Plain get/put rather than computeIfAbsent: two threads racing a miss resolve the same
        // method and one harmlessly overwrites the other, and the hit path stays free of the
        // mapping-function indirection.
        String fullClassName = basePackage + classNameSuffix;
        Class<?> targetClass = Class.forName(fullClassName);
        method = targetClass.getMethod(methodName, parameterTypes);
        METHOD_CACHE.put(key, method);
      }
      return (T) method.invoke(null, args); // Invoke static method, so obj is null
    } catch (ClassNotFoundException e) {
      throw new IllegalStateException(
        "Class not found for runtime " + runtime + ": " + e.getMessage(),
        e
      );
    } catch (NoSuchMethodException e) {
      throw new IllegalStateException(
        "Method not found for runtime " + runtime + ": " + e.getMessage(),
        e
      );
    } catch (InvocationTargetException e) {
      if (e.getTargetException() instanceof RuntimeException) {
        throw (RuntimeException) e.getTargetException();
      }
      throw new IllegalStateException(
        "Error invoking method for runtime " + runtime + ": " + e.getMessage(),
        e
      );
    } catch (IllegalAccessException e) {
      throw new IllegalStateException(
        "Illegal access to method for runtime " +
          runtime +
          ": " +
          e.getMessage(),
        e
      );
    }
  }

  /**
   * Instantiates a MemorySegment for a functional interface using reflection.
   *
   * @param callbackInterfaceName The simple name of the jextract-generated functional interface (e.g., "ggml_log_callback").
   * @param callbackMethodName The name of the static factory method (e.g., "allocate").
   * @param targetObject     The object on which the actual callback method will be invoked.
   * @param targetMethodName The name of the method on the targetObject to be invoked by the native callback.
   * @param arena            The Arena to allocate the MemorySegment in.
   * @return A MemorySegment representing the native function pointer for the callback.
   */
  public static MemorySegment instantiateCallbackSegment(
    String callbackInterfaceName,
    String callbackMethodName,
    Object targetObject,
    String targetMethodName,
    Arena arena
  ) {
    String fullInterfaceName = basePackage + callbackInterfaceName;

    // --- 1. Load the interface class ---
    Class<?> callbackInterface;
    try {
      callbackInterface = Class.forName(fullInterfaceName);
    } catch (ClassNotFoundException e) {
      throw new IllegalStateException(
        "jextract-generated callback interface not found: " +
          fullInterfaceName +
          "\nVerify that jextract ran successfully and the classpath includes generated classes.",
        e
      );
    }

    // --- 2. Validate that the interface has a nested Function interface ---
    Class<?> functionInterface = null;
    for (Class<?> inner : callbackInterface.getDeclaredClasses()) {
      if ("Function".equals(inner.getSimpleName())) {
        functionInterface = inner;
        break;
      }
    }

    if (functionInterface == null) {
      throw new IllegalStateException(
        "Expected inner interface 'Function' not found in " +
          fullInterfaceName +
          "\nThis suggests jextract generation has changed. Expected structure: " +
          "class ggml_log_callback { public interface Function { void apply(...); } }"
      );
    }

    // --- 3. Create dynamic proxy implementing the Function interface ---
    Object proxyCallbackInstance = Proxy.newProxyInstance(
      callbackInterface.getClassLoader(),
      new Class<?>[] { functionInterface },
      (proxy, method, args) -> {
        try {
          Method targetMethod = targetObject
            .getClass()
            .getMethod(targetMethodName, method.getParameterTypes());
          return targetMethod.invoke(targetObject, args);
        } catch (NoSuchMethodException e) {
          throw new UnsupportedOperationException(
            "Callback method '" +
              method.getName() +
              "' not found on target object '" +
              targetObject.getClass().getName() +
              "' with matching signature.",
            e
          );
        } catch (InvocationTargetException e) {
          throw e.getCause();
        }
      }
    );

    // --- 4. Find the static allocate method: (Function, Arena) -> MemorySegment ---
    Method allocateMethod;
    try {
      allocateMethod = callbackInterface.getMethod(
        callbackMethodName,
        functionInterface,
        Arena.class
      );
    } catch (NoSuchMethodException e) {
      throw new IllegalStateException(
        "Static method '" +
          callbackMethodName +
          "' with signature (" +
          functionInterface.getName() +
          ", Arena) not found in " +
          fullInterfaceName +
          "\nThis suggests jextract generation has changed. Expected: " +
          "public static MemorySegment allocate(Function, Arena)",
        e
      );
    }

    // --- 5. Invoke allocate(null, proxy, arena) ---
    try {
      return (MemorySegment) allocateMethod.invoke(
        null,
        proxyCallbackInstance,
        arena
      );
    } catch (IllegalAccessException e) {
      throw new IllegalStateException(
        "Cannot access " +
          fullInterfaceName +
          "." +
          callbackMethodName +
          ". Ensure classes are in the same module or module is exported.",
        e
      );
    } catch (InvocationTargetException e) {
      throw new RuntimeException("Failed to create upcall stub", e.getCause());
    }
  }
}
