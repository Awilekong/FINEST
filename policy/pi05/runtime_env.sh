#!/usr/bin/env bash
# π0.5 所有启动脚本共用的运行时路径。
#
# 不写死任何个人目录：仓库根从本文件位置推导，其余全部可以用环境变量覆盖。
#
#   PI05_TOOLS_DIR    预置工具目录（uv 二进制、python 安装、各类缓存）。
#                     不设则自动找仓库同级的 ../tools；再找不到就退回
#                     XDG 默认路径 + PATH 上的 uv。
#   PI05_VENV_DIR     OpenPI 的 uv venv，默认 policy/pi05/venv
#   PI05_CONDA_ENV    conda 环境名，默认 forcejoco-mjlab
#   PI05_CONDA_SETUP  conda 的 activate 脚本，默认在几个常见位置里找
#
# 集群上通常只需要设 PI05_TOOLS_DIR，其余保持默认。

_PI05_RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_PI05_PROJECT_ROOT="$(cd "${_PI05_RUNTIME_DIR}/../.." && pwd -P)"
_PI05_CACHE_ROOT="${XDG_CACHE_HOME:-${HOME}/.cache}"
_PI05_DATA_ROOT="${XDG_DATA_HOME:-${HOME}/.local/share}"

PI05_PROJECT_ROOT="${PI05_PROJECT_ROOT:-${_PI05_PROJECT_ROOT}}"

# 预置工具目录是可选的。有就用它做各路缓存的根，没有就走 XDG 默认——
# 后者在任何机器上都能跑起来，只是首次会重新下载 python 和依赖。
if [[ -z "${PI05_TOOLS_DIR:-}" && -d "${_PI05_PROJECT_ROOT}/../tools" ]]; then
  PI05_TOOLS_DIR="$(cd "${_PI05_PROJECT_ROOT}/.." && pwd -P)/tools"
fi
if [[ -n "${PI05_TOOLS_DIR:-}" ]]; then
  PI05_UV_BIN="${PI05_UV_BIN:-${PI05_TOOLS_DIR}/uv-bin/uv}"
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${PI05_TOOLS_DIR}/uv-python}"
  PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR:-${PI05_TOOLS_DIR}/uv-cache}"
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${PI05_TOOLS_DIR}/openpi_cache}"
  HF_HOME="${HF_HOME:-${PI05_TOOLS_DIR}/hf_home}"
fi

PI05_UV_BIN="${PI05_UV_BIN:-$(command -v uv || true)}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${_PI05_DATA_ROOT}/uv/python}"
PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR:-${UV_CACHE_DIR:-${_PI05_CACHE_ROOT}/uv}}"
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${_PI05_CACHE_ROOT}/openpi}"
HF_HOME="${HF_HOME:-${_PI05_CACHE_ROOT}/huggingface}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PI05_VENV_DIR="${PI05_VENV_DIR:-${_PI05_RUNTIME_DIR}/venv}"
PI05_CONDA_ENV="${PI05_CONDA_ENV:-forcejoco-mjlab}"

export PI05_PROJECT_ROOT
export PI05_TOOLS_DIR
export PI05_UV_BIN
export UV_PYTHON_INSTALL_DIR
export PI05_UV_CACHE_DIR
export UV_CACHE_DIR
export OPENPI_DATA_HOME
export HF_HOME
export HF_ENDPOINT
export PI05_VENV_DIR
export PI05_CONDA_ENV

# 自定义任务的入口命令拿到的是一个没激活 conda 的 shell，所以每个脚本都得自己激活。
# 不同镜像里 conda 的安装位置不一样，挨个试。
pi05_activate_conda() {
  local setup="${PI05_CONDA_SETUP:-}"
  if [[ -z "${setup}" ]]; then
    local candidate
    for candidate in \
      /root/miniconda3/bin/activate \
      /opt/conda/bin/activate \
      "${HOME}/miniconda3/bin/activate" \
      "${HOME}/anaconda3/bin/activate"; do
      [[ -f "${candidate}" ]] && { setup="${candidate}"; break; }
    done
  fi
  if [[ -z "${setup}" ]]; then
    echo "找不到 conda 的 activate 脚本，请设 PI05_CONDA_SETUP" >&2
    return 1
  fi
  # 裸 source 会把调用方的位置参数（$1、$2…）当成 activate 的参数传进去，
  # conda 会因为多余参数报错，所以先清空再还原。
  local saved=("$@")
  set --
  # shellcheck disable=SC1090
  . "${setup}"
  conda activate "${PI05_CONDA_ENV}" || return 1
  [[ ${#saved[@]} -eq 0 ]] || set -- "${saved[@]}"
}

unset _PI05_CACHE_ROOT
unset _PI05_DATA_ROOT
unset _PI05_RUNTIME_DIR
unset _PI05_PROJECT_ROOT
