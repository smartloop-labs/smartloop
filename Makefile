.PHONY: help install build build-speech fetch-speech run run-debug run-timing timing-summary run-single run-debug-single run-local test test-unit test-api test-cov build-binary check-apple-symbols upload-voice-model sign notarize archive archive-zip clean clean-server clean-actions

UNAME_S := $(shell uname -s)
DIST_DIR := dist/slp

# The crate version in Cargo.toml is the single source of truth (the binary
# reports it via `slp --version`).  Read the first `version =` line of the
# [package] table.
SLP_VERSION := $(shell awk -F'"' '/^\[package\]/{p=1;next} /^\[/{p=0} p && /^version *=/{print $$2; exit}' Cargo.toml)
SERVER_PLATFORM := $(shell uname -s | tr '[:upper:]' '[:lower:]')
RAW_ARCH := $(shell uname -m)

ifeq ($(RAW_ARCH),x86_64)
    SERVER_ARCH := amd64
else ifeq ($(RAW_ARCH),aarch64)
    SERVER_ARCH := arm64
else
    SERVER_ARCH := $(RAW_ARCH)
endif
ARCHIVE_NAME := $(SERVER_PLATFORM)-$(SERVER_ARCH)-slp.tar.gz

# Releases are published by CI, not from here: .github/workflows/build.yml
# uploads every platform's archive to Cloudflare R2 (smartloop-releases),
# served at https://dl.smartloop.ai. The embedding GGUF lives there too, under
# embeddings/; it is named by model and shared across releases.
# Defaults mirror the app's slp_embedding_gguf_file / _base_url settings.
EMBED_GGUF_FILE ?= $(or $(SLP_EMBEDDING_GGUF_FILE),bge-m3-Q4_K_M.gguf)
EMBED_GGUF_BASE_URL ?= $(or $(SLP_EMBEDDING_GGUF_BASE_URL),https://dl.smartloop.ai/embeddings)
# The speech (Whisper) model is kept the same way, under speech/.
# The file must be the default in speech::MODELS; the URL mirrors the
# app's slp_speech_model_base_url setting.
SPEECH_MODEL_FILE ?= $(or $(SLP_SPEECH_MODEL_FILE),ggml-base-q5_1.bin)
SPEECH_MODEL_BASE_URL ?= $(or $(SLP_SPEECH_MODEL_BASE_URL),https://dl.smartloop.ai/speech)
WIN_ARCHIVE_NAME := windows-amd64-slp.zip

# Detect platform
ifeq ($(UNAME_S),Linux)
    PLATFORM := linux
else ifeq ($(UNAME_S),Darwin)
    PLATFORM := darwin
else
    PLATFORM := windows
endif

ifeq ($(PLATFORM),windows)
    EXE := .exe
else
    EXE :=
endif

# --- cargo ---------------------------------------------------------------------
CARGO ?= cargo
# Honour CARGO_TARGET_DIR so the binary is found wherever cargo puts it.
TARGET_DIR := $(or $(CARGO_TARGET_DIR),target)
RELEASE_BIN := $(TARGET_DIR)/release/slp$(EXE)
DIST_BIN := $(DIST_DIR)/slp$(EXE)

# Speech to text is a second program, slp-speech, built from its own crate in
# speech/ (whisper.cpp and llama.cpp can't share a binary: each brings ggml).
# It is built with the same GPU features and CPU baseline as slp and shipped
# beside it, where slp looks for it.
SPEECH_DIR := speech
# Where it is built can be moved (SPEECH_TARGET_DIR=...): on Windows the
# whisper.cpp build nests deep enough under speech/target that MSBuild's file
# tracker runs past the 260-character path limit (FTK1011), so CI builds it in
# a short directory.
SPEECH_TARGET_DIR ?= $(or $(CARGO_TARGET_DIR),$(SPEECH_DIR)/target)
SPEECH_BIN := $(SPEECH_TARGET_DIR)/release/slp-speech$(EXE)

# GPU backends for llama.cpp (cargo features forwarded to llama-cpp-2):
# Metal on macOS, Vulkan on Linux (amd64/arm64) and Windows.  Vulkan builds
# need the Vulkan SDK (headers, loader, glslc) at build time.  Override with
# e.g. `make build CARGO_FEATURES=` for a CPU-only build, or
# `CARGO_FEATURES="metal vulkan"` on macOS to add Vulkan via MoltenVK.
ifeq ($(PLATFORM),darwin)
    CARGO_FEATURES ?= metal
else
    CARGO_FEATURES ?= vulkan
endif

# llama.cpp is compiled by llama-cpp-sys-2's build script, which forwards every
# GGML_* and CMAKE_* environment variable to CMake.  ggml would otherwise
# default to -march=native; pin a portable x86-64-v3 (AVX2) baseline on
# Linux/Windows so CI-built binaries don't emit AVX-512 and SIGILL on CPUs that
# lack it.
GGML_X86_PORTABLE := GGML_NATIVE=OFF GGML_AVX2=ON
# Linux arm64 gets the same treatment: armv8.2-a with dotprod + fp16 covers
# Graviton2+, Ampere Altra, Grace / DGX Spark and the CI's Cobalt runners
# without emitting SVE/i8mm that older cores lack.  (llama-cpp-sys-2 itself
# pins GGML_CPU_ARM_ARCH=armv8-a for non-native aarch64 Linux builds, which
# wins over the env value; either way the result is portable.)
GGML_ARM_PORTABLE := GGML_NATIVE=OFF GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
# On macOS, llama.cpp's vendored cpp-httplib looks for OpenSSL, which only the
# server and tools use (both off here).  The macos-15 runner finds a partial
# Homebrew OpenSSL and the CMake generate step fails ("links to OpenSSL::SSL
# but the target was not found"); a user's machine has no Homebrew prefix to
# link against anyway.  Tell CMake not to look.
ifeq ($(PLATFORM),darwin)
    GGML_ENV := CMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE
else ifeq ($(RAW_ARCH),aarch64)
    GGML_ENV := $(GGML_ARM_PORTABLE)
else
    GGML_ENV := $(GGML_X86_PORTABLE)
endif

# CMAKE_BUILD_PARALLEL_LEVEL parallelises the llama.cpp CMake build that
# llama-cpp-sys-2 drives.
JOBS := $(shell nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)
CARGO_ENV = $(GGML_ENV) CMAKE_BUILD_PARALLEL_LEVEL=$(JOBS)
CARGO_FEATURE_ARGS = $(if $(strip $(CARGO_FEATURES)),--features "$(CARGO_FEATURES)")
CARGO_BUILD = $(CARGO_ENV) $(CARGO) build --release $(CARGO_FEATURE_ARGS)
CARGO_RUN = SLP_SPEECH_BIN=$(abspath $(SPEECH_BIN)) $(CARGO_ENV) $(CARGO) run --release $(CARGO_FEATURE_ARGS) --bin slp --
SPEECH_BUILD = $(CARGO_ENV) $(CARGO) build --release $(CARGO_FEATURE_ARGS) --locked --manifest-path $(SPEECH_DIR)/Cargo.toml --target-dir $(SPEECH_TARGET_DIR)

# --- runtime libraries bundled next to slp -------------------------------------
# llama.cpp is linked statically, so the binary is self-contained except for
# the Vulkan loader, which the GPU driver's ICD plugs into.  Ship it so end
# users install nothing Vulkan-related:
#  - Linux: libvulkan.so.1 in dist/slp/lib/, found through the binary's
#    $ORIGIN/lib RUNPATH (set in build.rs).
#  - Windows: vulkan-1.dll next to slp.exe (the application dir is searched
#    first), plus the MSVC C++ runtime DLLs, deployed app-locally.
#  - macOS: nothing for Metal.  When built with the vulkan feature, the
#    Homebrew Vulkan loader + MoltenVK + an ICD manifest rewritten to point at
#    the bundled dylib go to dist/slp/lib/; slp aims the loader at that
#    manifest at startup (utils::runtime_env).
VULKAN_LINUX_LIB_DIRS := /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib
MSVC_RUNTIME_DLLS := vcruntime140.dll vcruntime140_1.dll msvcp140.dll

define BUNDLE_LINUX
@mkdir -p $(DIST_DIR)/lib
@found=; for d in $(VULKAN_LINUX_LIB_DIRS); do \
		if [ -e "$$d/libvulkan.so.1" ]; then \
			cp -L "$$d/libvulkan.so.1" $(DIST_DIR)/lib/ && found=1 && \
			echo "Bundled $$d/libvulkan.so.1" && break; \
		fi; \
	done; \
	if [ -z "$$found" ] && [ -n "$(filter vulkan,$(CARGO_FEATURES))" ]; then \
		echo "ERROR: libvulkan.so.1 not found (install libvulkan-dev / the Vulkan SDK)"; exit 1; \
	fi
endef

define BUNDLE_WINDOWS
@if [ -n "$(filter vulkan,$(CARGO_FEATURES))" ]; then \
		for p in "$$VULKAN_SDK/runtime/x64/vulkan-1.dll" "$${WINDIR:-C:/Windows}/System32/vulkan-1.dll"; do \
			if [ -f "$$p" ]; then cp "$$p" $(DIST_DIR)/ && echo "Bundled $$p" && break; fi; \
		done; \
		[ -f $(DIST_DIR)/vulkan-1.dll ] || { echo "ERROR: vulkan-1.dll not found (set VULKAN_SDK)"; exit 1; }; \
	fi
@for dll in $(MSVC_RUNTIME_DLLS); do \
		p="$${WINDIR:-C:/Windows}/System32/$$dll"; \
		if [ -f "$$p" ]; then cp "$$p" $(DIST_DIR)/ && echo "Bundled $$p"; fi; \
	done
endef

define BUNDLE_DARWIN
@if [ -n "$(filter vulkan,$(CARGO_FEATURES))" ]; then \
		set -e; mkdir -p $(DIST_DIR)/lib; found=; \
		for prefix in /opt/homebrew /usr/local; do \
			mvk="$$prefix/lib/libMoltenVK.dylib"; vk="$$prefix/lib/libvulkan.1.dylib"; icd=; \
			for sub in etc share; do \
				[ -f "$$prefix/$$sub/vulkan/icd.d/MoltenVK_icd.json" ] && icd="$$prefix/$$sub/vulkan/icd.d/MoltenVK_icd.json" && break; \
			done; \
			if [ -f "$$mvk" ] && [ -f "$$vk" ] && [ -n "$$icd" ]; then \
				cp -L "$$mvk" "$$vk" $(DIST_DIR)/lib/; \
				cp "$$icd" $(DIST_DIR)/lib/MoltenVK_icd.json; \
				plutil -replace ICD.library_path -string ./libMoltenVK.dylib $(DIST_DIR)/lib/MoltenVK_icd.json; \
				ref=$$(otool -L $(DIST_BIN) | awk '/libvulkan/{print $$1; exit}'); \
				[ -z "$$ref" ] || install_name_tool -change "$$ref" @executable_path/lib/libvulkan.1.dylib $(DIST_BIN); \
				found=1; echo "Bundled MoltenVK from $$prefix"; break; \
			fi; \
		done; \
		[ -n "$$found" ] || { echo "MoltenVK not found: need libMoltenVK.dylib, libvulkan.1.dylib and MoltenVK_icd.json under /opt/homebrew or /usr/local (brew install vulkan-loader molten-vk)"; exit 1; }; \
	fi
endef

# Bundle the GGUF embedding model so a packaged install works offline with no
# first-run download.  Placed at <install dir>/embeddings/<file>, which the
# embeddings loader resolves next to the executable.  Pulled from our own
# public bucket rather than the HuggingFace Hub (which gates GGUF downloads
# behind a token).  The download is retried; if it still fails, a local build
# carries on without the model (the app fetches it at runtime), but a release
# build sets REQUIRE_EMBEDDINGS=1 and fails instead: Studio's installer refuses
# an archive without it, and v1.2.20's linux-arm64 archive shipped without it
# after one connection reset.
EMBED_CACHE_DIR ?= build/embeddings
REQUIRE_EMBEDDINGS ?=
define BUNDLE_EMBEDDINGS
@mkdir -p $(EMBED_CACHE_DIR) $(DIST_DIR)/embeddings
@if [ ! -f "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE)" ]; then \
		echo "Downloading embedding model from $(EMBED_GGUF_BASE_URL)/$(EMBED_GGUF_FILE)"; \
		curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 "$(EMBED_GGUF_BASE_URL)/$(EMBED_GGUF_FILE)" -o "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE).part" \
			&& mv "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE).part" "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE)" \
			|| rm -f "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE).part"; \
	fi
@if [ -f "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE)" ]; then \
		cp "$(EMBED_CACHE_DIR)/$(EMBED_GGUF_FILE)" $(DIST_DIR)/embeddings/ && \
		echo "Bundled embedding model $(EMBED_GGUF_FILE)"; \
	else \
		rmdir $(DIST_DIR)/embeddings 2>/dev/null || true; \
		if [ -n "$(REQUIRE_EMBEDDINGS)" ]; then \
			echo "ERROR: could not bundle embedding GGUF and REQUIRE_EMBEDDINGS is set."; \
			exit 1; \
		fi; \
		echo "WARNING: could not bundle embedding GGUF; the app will download it at first use."; \
	fi
endef

# Bundle the speech model the same way, so voice input works offline from the
# first word.  Placed at <install dir>/speech/<file>, where slp looks before it
# downloads (local_model_path in src/speech.rs).  Same rules as the embedding
# model: a local build carries on without it, a release build sets
# REQUIRE_SPEECH_MODEL=1 and fails.
SPEECH_CACHE_DIR ?= build/speech
REQUIRE_SPEECH_MODEL ?=
define BUNDLE_SPEECH_MODEL
@mkdir -p $(SPEECH_CACHE_DIR) $(DIST_DIR)/speech
@if [ ! -f "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE)" ]; then \
		echo "Downloading speech model from $(SPEECH_MODEL_BASE_URL)/$(SPEECH_MODEL_FILE)"; \
		curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 "$(SPEECH_MODEL_BASE_URL)/$(SPEECH_MODEL_FILE)" -o "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE).part" \
			&& mv "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE).part" "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE)" \
			|| rm -f "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE).part"; \
	fi
@if [ -f "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE)" ]; then \
		cp "$(SPEECH_CACHE_DIR)/$(SPEECH_MODEL_FILE)" $(DIST_DIR)/speech/ && \
		echo "Bundled speech model $(SPEECH_MODEL_FILE)"; \
	else \
		rmdir $(DIST_DIR)/speech 2>/dev/null || true; \
		if [ -n "$(REQUIRE_SPEECH_MODEL)" ]; then \
			echo "ERROR: could not bundle speech model and REQUIRE_SPEECH_MODEL is set."; \
			exit 1; \
		fi; \
		echo "WARNING: could not bundle speech model; the app will download it at first use."; \
	fi
endef


# Bundle the read-aloud model (Kokoro) beside the Whisper one, under speech/,
# where slp looks before it downloads: the network, two pronunciation
# dictionaries and the English voices (about 14 MB), named as in speech::MODELS
# (each <name>|<url where it is published>|<sha256>).  Our bucket is tried
# first, then the published copy.  A local build carries on without it.
VOICE_MODEL_FILES := \
	kokoro-q8f16.onnx|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model_q8f16.onnx|04c658aec1b6008857c2ad10f8c589d4180d0ec427e7e6118ceb487e215c3cd0 \
	kokoro-us_gold.json|https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_gold.json|dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f \
	kokoro-us_silver.json|https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_silver.json|de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475 \
	kokoro-voices-af_alloy.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_alloy.bin|c4a6b876047fd7fb472edf4ebd63cfac7c3b958a7cae7c106e8f038ca6308c45 \
	kokoro-voices-af_aoede.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_aoede.bin|4a004c33430762e2461eedb2013fad808ef4ab3121f5300f554476caf58d8361 \
	kokoro-voices-af_bella.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_bella.bin|f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b \
	kokoro-voices-af_heart.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_heart.bin|d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b \
	kokoro-voices-af_jessica.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_jessica.bin|a240a5e3c15b43563d6e923bdca8ef5613a23471d9b77653694012435df23bd8 \
	kokoro-voices-af_kore.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_kore.bin|9be5221b6a941c04b561959b8ff0b06e809444dcc4ab7e75a7b23606f691819e \
	kokoro-voices-af_nicole.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_nicole.bin|cd2191ab31b914ed7b318416b0e4440fdf392ddad9106a060819aa600a64f59a \
	kokoro-voices-af_nova.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_nova.bin|18778272caa0d0eebaea251c35fd635f038434f9eee5e691d02a174bd328414f \
	kokoro-voices-af_river.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_river.bin|00a2bcf82b1d86e8f19902ede58c65ccf6c0e43b44b7d74fad54e5d8933c9c30 \
	kokoro-voices-af_sarah.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_sarah.bin|4409fbc125afabacc615d94db5398d847006a737b0247d6892b7a9a0007a2f0a \
	kokoro-voices-af_sky.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_sky.bin|4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9 \
	kokoro-voices-am_adam.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_adam.bin|162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716 \
	kokoro-voices-am_echo.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_echo.bin|3968b92c3c4cd1c4416dbded36c13eaa388a90d5788d02a13e4d781f5f8cf3c3 \
	kokoro-voices-am_eric.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_eric.bin|e8b5be17edd1e3636901ce7598baafe2dc8dd8ff707a0c23bf9e461add7e2832 \
	kokoro-voices-am_fenrir.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_fenrir.bin|c27989f741f7ee34d273a39d8a595cc0837d35f5ced9a29b7cc162614616df43 \
	kokoro-voices-am_liam.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_liam.bin|52403be32fd047c6a44517cb0bcd6b134f2a18baa73e70ef41651e0eab921ade \
	kokoro-voices-am_michael.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_michael.bin|1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1 \
	kokoro-voices-am_onyx.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_onyx.bin|da5d135b424164916d75a68ffb4c2abce3d7d5ccc82dd1ee6cf447ce286145e6 \
	kokoro-voices-am_puck.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_puck.bin|fcf73c989033e9233e0b98713eca600c8c74dcc1614b37009d5450ff4a2274a0 \
	kokoro-voices-am_santa.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_santa.bin|61150cf726ab6c5ed7a99f90a304f91f5a72c00c592e89ec94e5df11c319227a \
	kokoro-voices-bf_alice.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bf_alice.bin|08afa6ba24da61ea5e8efa139e5aadc938d83f0a6da5a900adaf763ac1da5573 \
	kokoro-voices-bf_emma.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bf_emma.bin|669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73 \
	kokoro-voices-bf_isabella.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bf_isabella.bin|3754352c4aaa46d17f27654ab7518d65b62ad6163a0f55a5f4330c2da2c4e94f \
	kokoro-voices-bf_lily.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bf_lily.bin|5e0ee32ebe64a467124976b14e69590746f1c4ce41a12b587a50c862edfea335 \
	kokoro-voices-bm_daniel.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bm_daniel.bin|6b3194bbceffb746733cbc22c8f593dd44e401a71d53895a2dca891bc595a1e8 \
	kokoro-voices-bm_fable.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bm_fable.bin|f889083196807b4adb15e9204252165f503b8d33d3982e681c52443c49d798f1 \
	kokoro-voices-bm_george.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bm_george.bin|c4b235a4c1f2cd3b939fed08b899ce9385638b763f7b73a59616c4fc9bd6c9bc \
	kokoro-voices-bm_lewis.bin|https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bm_lewis.bin|b8f671cef828c30e66fdf0b0756a76bba58f6bb3398cbbf27058642acbcedb97
REQUIRE_VOICE_MODEL ?=
define BUNDLE_VOICE_MODEL
@mkdir -p $(SPEECH_CACHE_DIR) $(DIST_DIR)/speech
@missing=0; for entry in $(foreach f,$(VOICE_MODEL_FILES),'$(f)'); do \
		name=$${entry%%|*}; rest=$${entry#*|}; url=$${rest%%|*}; sum=$${rest#*|}; \
		cached="$(SPEECH_CACHE_DIR)/$$name"; \
		if [ ! -f "$$cached" ]; then \
			for src in "$(SPEECH_MODEL_BASE_URL)/$$name" "$$url"; do \
				echo "Downloading $$name from $$src"; \
				if curl -fsSL --retry 5 --retry-all-errors --retry-delay 5 "$$src" -o "$$cached.part" \
					&& [ "$$( (sha256sum "$$cached.part" 2>/dev/null || shasum -a 256 "$$cached.part") | awk '{print $$1}')" = "$$sum" ]; then \
					mv "$$cached.part" "$$cached"; break; \
				fi; \
				rm -f "$$cached.part"; \
			done; \
		fi; \
		if [ -f "$$cached" ]; then cp "$$cached" $(DIST_DIR)/speech/; else missing=1; fi; \
	done; \
	if [ $$missing = 0 ]; then \
		echo "Bundled read-aloud model (Kokoro)"; \
	else \
		rm -f $(DIST_DIR)/speech/kokoro-*; \
		if [ -n "$(REQUIRE_VOICE_MODEL)" ]; then \
			echo "ERROR: could not bundle the read-aloud model and REQUIRE_VOICE_MODEL is set."; \
			exit 1; \
		fi; \
		echo "WARNING: could not bundle the read-aloud model; the app will download it at first use."; \
	fi
endef

# Upload the read-aloud files a packaged build bundles to our bucket, where
# SPEECH_MODEL_BASE_URL serves them, so builds and apps fetch them from us
# first.  Each is fetched and checked as BUNDLE_VOICE_MODEL does.  Needs the
# aws CLI with R2's AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and
# AWS_ENDPOINT_URL set, as the release job has them; DRY_RUN=1 only lists.
R2_BUCKET ?= smartloop-releases
upload-voice-model: REQUIRE_VOICE_MODEL = 1
upload-voice-model:
	$(BUNDLE_VOICE_MODEL)
	@for entry in $(foreach f,$(VOICE_MODEL_FILES),'$(f)'); do \
		name=$${entry%%|*}; \
		if [ -n "$(DRY_RUN)" ]; then \
			echo "would upload $(SPEECH_CACHE_DIR)/$$name to s3://$(R2_BUCKET)/speech/$$name"; \
		else \
			aws s3 cp "$(SPEECH_CACHE_DIR)/$$name" "s3://$(R2_BUCKET)/speech/$$name" \
				--cache-control "public, max-age=31536000, immutable" --no-progress || exit 1; \
		fi; \
	done

help:
	@echo "Available targets:"
	@echo ""
	@echo "  Development:"
	@echo "  install         - Fetch all crate dependencies (cargo fetch)"
	@echo "  build           - Release build of slp with GPU support (features: $(CARGO_FEATURES))"
	@echo "  run             - Start the agent (one process per project) with INFO logging"
	@echo "  run-debug       - Same, with LOG_LEVEL=DEBUG (verbose orchestrator/DAG/MCP logs); slp-speech from a release"
	@echo "  run-timing      - Same as run, timing each chat turn into $(TIMING_LOG)"
	@echo "  timing-summary  - Tabulate the timing log per turn; REQ=<id> lists one request"
	@echo "  run-single      - Start with one shared process for every project"
	@echo "  run-debug-single - run-single with LOG_LEVEL=DEBUG"
	@echo "  run-local       - Start the agent against the local API (http://localhost:8888)"
	@echo "  test            - Check slp --help, then run the full test suite (cargo test)"
	@echo "  build-speech    - Release build of slp-speech, the speech program slp starts (Whisper + Kokoro)"
	@echo "  upload-voice-model - Upload the bundled Kokoro files to R2 (speech/); DRY_RUN=1 lists them"
	@echo "  fetch-speech    - Download slp-speech from release SPEECH_RELEASE on dl.smartloop.ai (default: install.sh's)"
	@echo "  clean           - Remove cargo build output, dist/ and archives"
	@echo ""
	@echo "  Testing:"
	@echo "  test-unit       - Run unit tests only (lib + tests/unit)"
	@echo "  test-api        - Run API tests only (tests/api)"
	@echo "  test-cov        - Run tests with coverage report (needs cargo-llvm-cov)"
	@echo ""
	@echo "  Packaging:"
	@echo "  build-binary    - Build slp (cargo --release, --locked) and stage it in $(DIST_DIR)"
	@echo "  check-apple-symbols - Fail if dist/ references deprecated Accelerate LAPACK APIs (macOS)"
	@echo "  sign            - Code sign the binary (macOS only)"
	@echo "  notarize        - Notarize the binary with Apple (macOS only)"
	@echo "  archive         - Create slp tar.gz from dist/slp"
	@echo "  archive-zip     - Create windows-amd64-slp.zip from dist/slp"
	@echo "  clean-server    - Remove dist/ staging and archives"
	@echo "  clean-actions   - Delete all GitHub Actions workflow runs"

install:
	@echo "=== Fetching crate dependencies ==="
	$(CARGO) fetch --locked

build: build-speech
	@echo "=== Building slp v$(SLP_VERSION) (features: $(or $(CARGO_FEATURES),none)) ==="
	$(CARGO_BUILD)
	@echo "=== Build complete: $(RELEASE_BIN) ==="

build-speech:
	@echo "=== Building slp-speech (features: $(or $(CARGO_FEATURES),none)) ==="
	$(SPEECH_BUILD)

run: build-speech
	$(CARGO_RUN) agent start

# run-debug takes slp-speech from a published release on dl.smartloop.ai
# rather than building it (whisper.cpp is a long build, and speech is rarely
# what's being debugged): the release install.sh installs, or SPEECH_RELEASE=x.y.z,
# downloaded once, its checksum checked, and kept under $(SPEECH_CACHE).
# Only slp-speech and the libraries beside it are taken from the archive.
# On Windows, whose archive is a zip, it's built as before.
SPEECH_RELEASE ?= $(shell sed -n 's/^VERSION="\(.*\)"$$/\1/p' install.sh)
SPEECH_CACHE := $(or $(SLP_HOME),$(HOME)/.smartloop)/cache/slp-speech/$(SPEECH_RELEASE)
FETCHED_SPEECH_BIN := $(SPEECH_CACHE)/slp/slp-speech$(EXE)
SPEECH_RELEASE_URL := https://dl.smartloop.ai/slp/$(SPEECH_RELEASE)

ifeq ($(PLATFORM),windows)
DEBUG_SPEECH := build-speech
DEBUG_SPEECH_BIN := $(SPEECH_BIN)
else
DEBUG_SPEECH := fetch-speech
DEBUG_SPEECH_BIN := $(FETCHED_SPEECH_BIN)
endif

fetch-speech: $(FETCHED_SPEECH_BIN)

$(FETCHED_SPEECH_BIN):
	@test -n "$(SPEECH_RELEASE)" || { echo "ERROR: no release version (set SPEECH_RELEASE=x.y.z)"; exit 1; }
	@echo "=== Fetching slp-speech $(SPEECH_RELEASE) from $(SPEECH_RELEASE_URL) ==="
	@mkdir -p $(SPEECH_CACHE)
	@set -e; cd $(SPEECH_CACHE); \
		curl -fL --progress-bar -o $(ARCHIVE_NAME).part $(SPEECH_RELEASE_URL)/$(ARCHIVE_NAME); \
		want=$$(curl -fsSL $(SPEECH_RELEASE_URL)/checksums-sha256.txt | awk '$$2 == "$(ARCHIVE_NAME)" {print $$1}'); \
		got=$$( (sha256sum $(ARCHIVE_NAME).part 2>/dev/null || shasum -a 256 $(ARCHIVE_NAME).part) | awk '{print $$1}'); \
		if [ -z "$$want" ] || [ "$$want" != "$$got" ]; then \
			rm -f $(ARCHIVE_NAME).part; echo "ERROR: checksum mismatch for $(ARCHIVE_NAME) ($$got, expected $${want:-none listed})"; exit 1; \
		fi; \
		members=$$(tar -tzf $(ARCHIVE_NAME).part | grep -E '^slp/(slp-speech$(EXE)$$|lib/.)'); \
		tar -xzf $(ARCHIVE_NAME).part $$members; \
		rm -f $(ARCHIVE_NAME).part
	@test -x $(FETCHED_SPEECH_BIN) || { echo "ERROR: slp-speech is not in the $(SPEECH_RELEASE) archive"; exit 1; }
	@echo "=== slp-speech $(SPEECH_RELEASE): $(FETCHED_SPEECH_BIN) ==="

run-debug: $(DEBUG_SPEECH)
	LOG_LEVEL=DEBUG SLP_SPEECH_BIN=$(abspath $(DEBUG_SPEECH_BIN)) $(CARGO_ENV) $(CARGO) run --profile dev-run $(CARGO_FEATURE_ARGS) --bin slp -- agent start

# Timing goes to one JSONL file shared by the supervisor, model host and
# project agents; see "Request timing" in the README.
TIMING_LOG ?= $(or $(SLP_HOME),$(HOME)/.smartloop)/logs/slp-timing.jsonl

run-timing:
	SLP_TIMING=1 $(CARGO_RUN) agent start

timing-summary:
	scripts/timing-summary.sh "$(TIMING_LOG)" $(REQ)

# `run` and `run-debug` are supervised: one process per project behind :38540,
# sharing one model host.  Children inherit LOG_LEVEL and write to
# <project_dir>/agent.log as well as this terminal, so the orchestrator trace
# still shows up live.  These two fall back to the single shared process.
run-single:
	$(CARGO_RUN) agent start --no-supervised

run-debug-single:
	LOG_LEVEL=DEBUG $(CARGO_RUN) agent start --no-supervised

run-local:
	SLP_API_BASE=http://localhost:8888 $(CARGO_RUN) agent start

# Tests build without GPU features (CPU llama.cpp) so they run on any host.
test:
	@echo "=== Running tests ==="
	@echo "Checking slp --help..."
	@$(CARGO) run --quiet --bin slp -- --help
	@echo ""
	$(CARGO) test

test-unit:
	$(CARGO) test --lib --test unit

test-api:
	$(CARGO) test --test api

test-cov:
	@command -v cargo-llvm-cov >/dev/null 2>&1 || { echo "ERROR: install cargo-llvm-cov (cargo install cargo-llvm-cov)"; exit 1; }
	$(CARGO) llvm-cov --all-targets --summary-only

build-binary:
	@echo "Building slp v$(SLP_VERSION) with cargo (features: $(or $(CARGO_FEATURES),none))..."
	SLP_PACKAGED_BUILD=1 $(CARGO_BUILD) --locked
	@rm -rf $(DIST_DIR)
	@mkdir -p $(DIST_DIR)
	cp $(RELEASE_BIN) $(DIST_BIN)
	$(SPEECH_BUILD)
	cp $(SPEECH_BIN) $(DIST_DIR)/slp-speech$(EXE)
ifeq ($(PLATFORM),linux)
	$(BUNDLE_LINUX)
else ifeq ($(PLATFORM),darwin)
	$(BUNDLE_DARWIN)
else
	$(BUNDLE_WINDOWS)
endif
	$(BUNDLE_EMBEDDINGS)
	$(BUNDLE_SPEECH_MODEL)
	$(BUNDLE_VOICE_MODEL)
	@echo "Verifying binary..."
	@$(DIST_BIN) --version || (echo "ERROR: slp binary verification failed" && exit 1)
	@test -x $(DIST_DIR)/slp-speech$(EXE) || (echo "ERROR: slp-speech was not bundled" && exit 1)
	@echo "Binary verified successfully."

# Guard against the App Store "non-public or deprecated APIs" rejection that
# blocks Studio's Mac App Store build, which bundles this framework wholesale.
# The offenders are the legacy Accelerate LAPACK helpers that have no
# $NEWLAPACK replacement, pulled in when a dependency links Accelerate's LAPACK
# rather than shipping its own BLAS (llama.cpp is built with GGML_BLAS=OFF).
# Scans every Mach-O in dist/ — the slp binary itself and any bundled dylib —
# for an *undefined* reference; a library that defines the symbol itself is
# not an Apple API reference and is fine.
DEPRECATED_APPLE_SYMS := _dcabs1_|_lsame_|_xerbla_array__

check-apple-symbols:
ifeq ($(PLATFORM),darwin)
	@echo "=== Scanning $(DIST_DIR) for deprecated Accelerate LAPACK symbols ==="
	@hits=$$(find $(DIST_DIR) -type f -print0 | xargs -0 file | grep 'Mach-O' | cut -d: -f1 \
		| while read -r bin; do \
			nm -u -arch all "$$bin" 2>/dev/null | grep -qE "^ *($(DEPRECATED_APPLE_SYMS))$$" && echo "$$bin"; \
		done | sort); \
	if [ -n "$$hits" ]; then \
		echo "FAIL: these binaries reference deprecated Accelerate LAPACK APIs:"; \
		echo "$$hits" | sed 's/^/  /'; \
		echo "App Store review will reject the bundle. Rebuild the offending"; \
		echo "dependency against its own BLAS instead of Accelerate."; \
		exit 1; \
	fi
	@echo "OK: no references to deprecated Accelerate LAPACK APIs."
else
	@echo "check-apple-symbols: macOS only — skipped."
endif

sign:
ifeq ($(PLATFORM),darwin)
	@echo "=== Signing binary ==="
	@# Notarization rejects the bundle if ANY Mach-O inside lacks a Developer ID
	@# signature with hardened runtime, so sign every bundled Mach-O (MoltenVK /
	@# Vulkan loader in a Vulkan build) before the slp binary itself.
	@find $(DIST_DIR) -type f ! -path "$(DIST_BIN)" -print0 | xargs -0 file | \
		grep 'Mach-O' | cut -d: -f1 | while read -r bin; do \
		codesign --force --options runtime --timestamp \
			--entitlements packaging/macos/entitlements.mac.plist \
			--sign "$(APPLE_DEVELOPER_ID)" "$$bin" || exit 1; \
	done
	codesign --force --options runtime --timestamp \
		--entitlements packaging/macos/entitlements.mac.plist \
		--sign "$(APPLE_DEVELOPER_ID)" \
		$(DIST_BIN)
	@echo "Signing complete"
	codesign -v $(DIST_BIN)
else
	@echo "Skipping code signing (not macOS)"
endif

notarize:
ifeq ($(PLATFORM),darwin)
	@echo "=== Notarizing binary ==="
	ditto -c -k --keepParent $(DIST_DIR) slp-notarize.zip
	@# notarytool exits 0 even on an Invalid verdict — check the status
	@# ourselves and surface Apple's per-file log before failing.
	@set -e; \
	xcrun notarytool submit slp-notarize.zip \
		--apple-id "$(APPLE_ID)" \
		--password "$(APPLE_APP_PASSWORD)" \
		--team-id "$(APPLE_TEAM_ID)" \
		--wait --output-format json | tee notarize-result.json; \
	ID=$$(plutil -extract id raw -o - notarize-result.json); \
	STATUS=$$(plutil -extract status raw -o - notarize-result.json); \
	if [ "$$STATUS" != "Accepted" ]; then \
		echo "Notarization failed with status: $$STATUS"; \
		xcrun notarytool log "$$ID" \
			--apple-id "$(APPLE_ID)" \
			--password "$(APPLE_APP_PASSWORD)" \
			--team-id "$(APPLE_TEAM_ID)"; \
		exit 1; \
	fi
	@rm -f slp-notarize.zip notarize-result.json
	@echo "Notarization complete"
else
	@echo "Skipping notarization (not macOS)"
endif

archive:
	@echo "Packaging $(ARCHIVE_NAME)..."
	@cd dist && tar czf ../$(ARCHIVE_NAME) slp/
	@echo "Created $(ARCHIVE_NAME)"

# Same layout as the tarballs: a top-level slp/ folder holding slp.exe.
# 7-Zip ships on the GitHub Windows runners; fall back to zip, then to the
# Windows bsdtar (tar.exe -a picks the zip format from the extension).
archive-zip:
	@echo "Packaging $(WIN_ARCHIVE_NAME)..."
	@rm -f $(WIN_ARCHIVE_NAME)
	@if command -v 7z >/dev/null 2>&1; then \
		cd dist && 7z a -tzip -bso0 -bsp0 ../$(WIN_ARCHIVE_NAME) slp; \
	elif command -v zip >/dev/null 2>&1; then \
		cd dist && zip -qr ../$(WIN_ARCHIVE_NAME) slp; \
	else \
		"$${SYSTEMROOT:-C:/Windows}/System32/tar.exe" -a -cf $(WIN_ARCHIVE_NAME) -C dist slp; \
	fi
	@echo "Created $(WIN_ARCHIVE_NAME)"

clean-server:
	@echo "Cleaning packaging artifacts..."
	@rm -rf $(DIST_DIR) slp-*.tar.gz *-slp.tar.gz $(WIN_ARCHIVE_NAME) slp-notarize.zip notarize-result.json
	@echo "Cleaned"

clean-actions:
	@echo "Cleaning Release workflow runs (keeping v$(SLP_VERSION))..."
	@gh run list --workflow "Release" --limit 100 --json databaseId,displayTitle --jq '.[] | select(.displayTitle != "v$(SLP_VERSION)") | "\(.databaseId)\t\(.displayTitle)"' | \
		while IFS=$$'\t' read -r id title; do \
			echo "Deleting: $$title ($$id)"; \
			gh run delete "$$id" 2>/dev/null || true; \
		done
	@echo "Done"

clean: clean-server
	@echo "Cleaning cargo build output..."
	$(CARGO) clean
	@rm -rf build dist $(ARCHIVE_NAME)
	@echo "Cleaned"

.DEFAULT_GOAL := help
