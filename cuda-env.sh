# Locate a local CUDA toolkit when nvcc is not already on PATH.
# GPU builds stay explicit; this only reuses a toolkit already installed on the machine.
# Role: sourced helper, not a standalone installer. setup.sh and setup-trellis.sh
# `source ./cuda-env.sh` before compiling torchmcubes or TRELLIS native extensions.
# Because it is sourced, a missing nvcc uses `return 1` when possible and `exit 1`
# only if return is invalid (script executed rather than sourced).
# Side effects: may export CUDA_HOME, PATH, LIBRARY_PATH, LD_LIBRARY_PATH,
# CMAKE_LIBRARY_PATH, CMAKE_ARGS, CPATH, and CPLUS_INCLUDE_PATH; may create
# .cuda-shim/libnvrtc.so; may rewrite a writable CUDA 12.8 host_config.h.
# U1_CUDA_PREFER=12.8 selects the 12.8 search list. U1_CUDA_HOME overrides the
# first 12.8 candidate. CUDA_HOME and CUDA_PATH are consulted if nvcc is absent.

# The 12.8 candidate list is backslash-continued, so notes stay outside that list.
# Order: U1_CUDA_HOME, a machine-local 12.8 tree, ~/.local/cuda-12.8, /usr/local/cuda-12.8.
# Optional 12.8-first search. The host_config.h rewrite raises the GCC ceiling
# from 14 to 16 so a newer host compiler can still compile CUDA 12.8 sources.
# sed -i edits the toolkit tree in place when that header is writable.
# This file is sourced, not executed. Exports must persist in the caller.
# U1_CUDA_PREFER=12.8 searches a 12.8-first candidate list before the generic search.
if [[ "${U1_CUDA_PREFER:-}" == 12.8 ]]; then
  for candidate in \
    "${U1_CUDA_HOME:-}" \
    /run/media/ojoseph/git-repo/dev-data/cuda-12.8 \
    "$HOME/.local/cuda-12.8" \
    /usr/local/cuda-12.8; do
    # First candidate with an executable nvcc wins. Empty U1_CUDA_HOME is skipped.
    if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]]; then
      # CUDA_HOME is the toolkit root later native builds and this file consult.
      export CUDA_HOME="$candidate"
      # Prepend toolkit bin so nvcc and related tools resolve from this CUDA_HOME.
      export PATH="$CUDA_HOME/bin:$PATH"
      # CUDA 12.8 host_config.h rejects GCC newer than 14. If the header is writable,
      # raise that ceiling to 16 so a newer host compiler can still compile.
      if [[ -w "$CUDA_HOME/include/crt/host_config.h" ]] && grep -q '__GNUC__ > 14' "$CUDA_HOME/include/crt/host_config.h"; then
        # In-place edit of the toolkit tree. A read-only toolkit skips this rewrite.
        sed -i 's/__GNUC__ > 14/__GNUC__ > 16/' "$CUDA_HOME/include/crt/host_config.h"
      fi
      # Tell the operator which 12.8 toolkit was selected, then stop the candidate loop.
      echo "Using CUDA 12.8 compiler at $CUDA_HOME"
      break
    fi
  done
fi

# If nvcc is still missing, search CUDA_HOME, CUDA_PATH, a machine-local 13.4
# tree, then common /usr/local prefixes. First executable nvcc wins.
# Generic search runs only when nvcc is still missing after the optional 12.8 pass.
if ! command -v nvcc >/dev/null 2>&1; then
  # Candidate order: CUDA_HOME, CUDA_PATH, a machine-local 13.4 tree, then common
  # /usr/local prefixes including 13.4, 12.8, and 12.4.
  candidates=(
    "${CUDA_HOME:-}"
    "${CUDA_PATH:-}"
    "$HOME/MobyAI-NVMe/runtimes/cuda-13.4.3"
    /usr/local/cuda
    /usr/local/cuda-13.4
    /usr/local/cuda-12.8
    /usr/local/cuda-12.4
  )
  for candidate in "${candidates[@]}"; do
    # First executable nvcc in the generic list wins. Empty CUDA_HOME/CUDA_PATH skipped.
    if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]]; then
      export CUDA_HOME="$candidate"
      export PATH="$CUDA_HOME/bin:$PATH"
      # Generic-path message, distinct from the 12.8-prefer message above.
      echo "Using CUDA toolkit at $CUDA_HOME"
      break
    fi
  done
fi

# Still no nvcc: fail the caller. return works when sourced; exit is the fallback
# if this file was executed as a script (return is invalid outside a function/source).
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Install a CUDA toolkit or set CUDA_HOME." >&2
  return 1 2>/dev/null || exit 1
fi

# Find libnvrtc in the toolkit or in NVIDIA wheels already installed in .venv
# or .trellis. Native builds often link -lnvrtc and expect the unversioned name.
# Search the toolkit lib dirs, then NVIDIA wheels already installed in .venv or .trellis.
# The libdir list is backslash-continued, so notes stay outside that list.
# Accept libnvrtc.so or the versioned .so.12 / .so.13 names.
nvrtc_dir=""
for libdir in \
  "${CUDA_HOME:-}/lib64" \
  "${CUDA_HOME:-}/lib" \
  "${CUDA_HOME:-}/targets/x86_64-linux/lib" \
  "$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib" \
  "$PWD/.trellis/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib"; do
  if [[ -e "$libdir/libnvrtc.so" || -e "$libdir/libnvrtc.so.12" || -e "$libdir/libnvrtc.so.13" ]]; then
    nvrtc_dir="$libdir"
    break
  fi
done

# Shim directory: symlink the first libnvrtc.so* to libnvrtc.so and prepend it
# to linker search paths. CMAKE_ARGS records the explicit library path.
if [[ -n "$nvrtc_dir" ]]; then
  mkdir -p "$PWD/.cuda-shim"
  nvrtc_lib="$(find "$nvrtc_dir" -maxdepth 1 -name 'libnvrtc.so*' | sort | head -n 1)"
  if [[ -n "$nvrtc_lib" ]]; then
    ln -sfn "$nvrtc_lib" "$PWD/.cuda-shim/libnvrtc.so"
  fi
  export LIBRARY_PATH="$PWD/.cuda-shim:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$PWD/.cuda-shim:${LD_LIBRARY_PATH:-}"
  export CMAKE_LIBRARY_PATH="$PWD/.cuda-shim:${CMAKE_LIBRARY_PATH:-}"
  export CMAKE_ARGS="${CMAKE_ARGS:-} -DCUDA_nvrtc_LIBRARY=$PWD/.cuda-shim/libnvrtc.so"
fi

# The local CUDA toolkit can be missing math headers that PyTorch wheels already ship.
# Walk nvidia/*/include and nvidia/*/lib inside .venv and .trellis and prepend them.
# PyTorch wheels ship NVIDIA headers and libs that a local toolkit may lack.
# Walk both GPU venvs; a missing nvidia/ tree is skipped.
for env_root in "$PWD/.venv" "$PWD/.trellis"; do
  nvidia_root="$env_root/lib/python3.11/site-packages/nvidia"
  [[ -d "$nvidia_root" ]] || continue
  while IFS= read -r inc; do
    export CPATH="$inc:${CPATH:-}"
    export CPLUS_INCLUDE_PATH="$inc:${CPLUS_INCLUDE_PATH:-}"
  done < <(find "$nvidia_root" -type d -name include)
  while IFS= read -r lib; do
    export LIBRARY_PATH="$lib:${LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
  done < <(find "$nvidia_root" -type d -name lib)
done

# Some toolkit layouts put runtime libs in $CUDA_HOME/lib rather than lib64.
if [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME}/lib" ]]; then
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
fi
