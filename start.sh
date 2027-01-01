#!/usr/bin/env bash
# ==============================================================================
# VeriTrace — One-Command Ubuntu Startup Script (FastAPI Backend + Vite Frontend)
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="${ROOT_DIR}/backend"
FRONTEND_DIR="${ROOT_DIR}/frontend"
ENV_FILE="${ROOT_DIR}/.env"

# Prefer system Node.js if present; otherwise use bundled portable Node runtime
if ! command -v npm >/dev/null 2>&1 && [[ -d "${ROOT_DIR}/.node/bin" ]]; then
  export PATH="${ROOT_DIR}/.node/bin:${PATH}"
fi

# 1. Check .env and GEMINI_API_KEY
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "[VeriTrace] WARNING: ${ENV_FILE} not found."
  echo "            Creating .env from .env.example — insert your GEMINI_API_KEY to enable LLM stages."
  cp "${ROOT_DIR}/.env.example" "${ENV_FILE}"
fi

# Load non-comment env vars safely
set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

if [[ -z "${GEMINI_API_KEY:-}" || "${GEMINI_API_KEY}" == "your_gemini_api_key_here" || "${GEMINI_API_KEY}" == "your_real_gemini_api_key" ]]; then
  echo "================================================================================"
  echo "[VeriTrace] NOTICE: GEMINI_API_KEY is not set in ${ENV_FILE}."
  echo "            Retrieval Explorer & document indexing work offline immediately,"
  echo "            but Query Workbench & Ablation Lab require a valid GEMINI_API_KEY."
  echo "            Edit ${ENV_FILE} and set: GEMINI_API_KEY=your_real_gemini_api_key"
  echo "================================================================================"
fi

# 2. Verify Python virtual environment & Node toolchain
if [[ ! -x "${BACKEND_DIR}/.venv/bin/uvicorn" ]]; then
  echo "[VeriTrace] ERROR: Backend virtualenv not found at ${BACKEND_DIR}/.venv"
  echo "            Run: python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt"
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "[VeriTrace] ERROR: npm not found in PATH or ${ROOT_DIR}/.node/bin."
  echo "            Install Node.js 20+ (LTS) and run: cd frontend && npm install"
  exit 1
fi

if [[ ! -d "${FRONTEND_DIR}/node_modules" ]]; then
  echo "[VeriTrace] Installing frontend npm dependencies..."
  npm --prefix "${FRONTEND_DIR}" install
fi

# 3. Trap SIGINT / SIGTERM for clean shutdown of both processes
API_PID=""
WEB_PID=""

cleanup() {
  echo ""
  echo "[VeriTrace] Shutting down backend and frontend cleanly..."
  if [[ -n "${WEB_PID}" ]] && kill -0 "${WEB_PID}" 2>/dev/null; then
    kill "${WEB_PID}" 2>/dev/null || true
  fi
  if [[ -n "${API_PID}" ]] && kill -0 "${API_PID}" 2>/dev/null; then
    kill "${API_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  echo "[VeriTrace] Shutdown complete."
}
trap cleanup SIGINT SIGTERM EXIT

# 4. Launch Backend (FastAPI + Uvicorn) & Frontend (Vite)
echo "[VeriTrace] Starting FastAPI backend on http://localhost:${BACKEND_PORT} ..."
PYTHONPATH="${BACKEND_DIR}" "${BACKEND_DIR}/.venv/bin/uvicorn" app.main:app \
  --host "${BACKEND_HOST:-0.0.0.0}" \
  --port "${BACKEND_PORT}" &
API_PID=$!

echo "[VeriTrace] Starting Vite React workbench on http://localhost:${FRONTEND_PORT} ..."
npm --prefix "${FRONTEND_DIR}" run dev -- --port "${FRONTEND_PORT}" &
WEB_PID=$!

echo "================================================================================"
echo "  VeriTrace Workbench : http://localhost:${FRONTEND_PORT}"
echo "  FastAPI Swagger UI  : http://localhost:${BACKEND_PORT}/docs"
echo "  Press Ctrl+C to stop both services cleanly."
echo "================================================================================"

wait "${API_PID}" "${WEB_PID}"
