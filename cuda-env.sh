# Locate a local CUDA toolkit when nvcc is not already on PATH.
# GPU builds stay explicit; this only reuses a toolkit already installed on the machine.

if [[ "${U1_CUDA_PREFER:-}" == 12.8 ]]; then
  for candidate in \
    "${U1_CUDA_HOME:-}" \
    /run/media/ojoseph/git-repo/dev-data/cuda-12.8 \
    "$HOME/.local/cuda-12.8" \
    /usr/local/cuda-12.8; do
    if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]]; then
      export CUDA_HOME="$candidate"
      export PATH="$CUDA_HOME/bin:$PATH"
      if [[ -w "$CUDA_HOME/include/crt/host_config.h" ]] && grep -q '__GNUC__ > 14' "$CUDA_HOME/include/crt/host_config.h"; then
        sed -i 's/__GNUC__ > 14/__GNUC__ > 16/' "$CUDA_HOME/include/crt/host_config.h"
      fi
      echo "Using CUDA 12.8 compiler at $CUDA_HOME"
      break
    fi
  done
fi

if ! command -v nvcc >/dev/null 2>&1; then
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
    if [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]]; then
      export CUDA_HOME="$candidate"
      export PATH="$CUDA_HOME/bin:$PATH"
      echo "Using CUDA toolkit at $CUDA_HOME"
      break
    fi
  done
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. Install a CUDA toolkit or set CUDA_HOME." >&2
  return 1 2>/dev/null || exit 1
fi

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

if [[ -n "${CUDA_HOME:-}" && -d "${CUDA_HOME}/lib" ]]; then
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
fi
