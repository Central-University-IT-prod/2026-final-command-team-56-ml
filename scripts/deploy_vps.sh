#!/usr/bin/env bash
set -Eeuo pipefail

DEPLOY_PATH="${DEPLOY_PATH:-/home/ubuntu/true-true-ml}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yml}"
HEALTHCHECK_URL="${HEALTHCHECK_URL:-http://127.0.0.1:8000/health}"
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-300}"
LOG_TAIL_LINES="${LOG_TAIL_LINES:-150}"
DOCKER_CMD=()
COMPOSE_CMD=()

log() {
  printf '[deploy] %s\n' "$*"
}

restart_stack() {
  if "${COMPOSE_CMD[@]}" up -d --force-recreate --remove-orphans; then
    return 0
  fi

  log "Standard recreate failed, retrying with clean restart for legacy docker-compose"
  "${COMPOSE_CMD[@]}" down --remove-orphans || true
  "${COMPOSE_CMD[@]}" up -d --remove-orphans
}

wait_for_health() {
  if ! command -v curl >/dev/null 2>&1; then
    log "curl is not installed on VPS, skipping health check"
    return 0
  fi

  log "Waiting for health endpoint: ${HEALTHCHECK_URL}"
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  until curl --silent --fail "${HEALTHCHECK_URL}" >/dev/null; do
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      log "Health check timeout after ${WAIT_HEALTH_SECONDS}s"
      return 1
    fi
    sleep 3
  done

  log "Health check passed"
}

configure_docker_access() {
  if docker info >/dev/null 2>&1; then
    DOCKER_CMD=(docker)
    return 0
  fi

  if command -v sudo >/dev/null 2>&1 && sudo -n docker info >/dev/null 2>&1; then
    DOCKER_CMD=(sudo -n docker)
    return 0
  fi

  return 1
}

configure_compose_cmd() {
  local candidates=()

  if "${DOCKER_CMD[@]}" compose version >/dev/null 2>&1; then
    candidates+=("${DOCKER_CMD[*]} compose")
  fi

  if command -v docker-compose >/dev/null 2>&1 && docker-compose version >/dev/null 2>&1; then
    candidates+=("docker-compose")
  fi

  if command -v sudo >/dev/null 2>&1 && sudo -n docker-compose version >/dev/null 2>&1; then
    candidates+=("sudo -n docker-compose")
  fi

  local candidate
  for candidate in "${candidates[@]}"; do
    case "${candidate}" in
      "docker-compose")
        if docker-compose -f "${COMPOSE_FILE}" ps >/dev/null 2>&1; then
          COMPOSE_CMD=(docker-compose -f "${COMPOSE_FILE}")
          return 0
        fi
        ;;
      "sudo -n docker-compose")
        if sudo -n docker-compose -f "${COMPOSE_FILE}" ps >/dev/null 2>&1; then
          COMPOSE_CMD=(sudo -n docker-compose -f "${COMPOSE_FILE}")
          return 0
        fi
        ;;
      *)
        if "${DOCKER_CMD[@]}" compose -f "${COMPOSE_FILE}" ps >/dev/null 2>&1; then
          COMPOSE_CMD=("${DOCKER_CMD[@]}" compose -f "${COMPOSE_FILE}")
          return 0
        fi
        ;;
    esac
  done

  return 1
}

print_logs_on_error() {
  local exit_code=$?
  log "Deployment failed with exit code ${exit_code}"
  if [ "${#COMPOSE_CMD[@]}" -gt 0 ] && [ -f "${DEPLOY_PATH}/${COMPOSE_FILE}" ]; then
    (
      cd "${DEPLOY_PATH}" &&
      "${COMPOSE_CMD[@]}" logs --tail "${LOG_TAIL_LINES}"
    ) || true
  fi
  exit "${exit_code}"
}

trap print_logs_on_error ERR

if ! command -v docker >/dev/null 2>&1; then
  log "docker is not installed on VPS"
  exit 1
fi

if ! configure_docker_access; then
  log "Docker is installed, but current user has no access to Docker socket."
  log "Add the deploy user to the docker group or allow passwordless sudo for docker/docker-compose."
  exit 1
fi

if [ ! -d "${DEPLOY_PATH}" ]; then
  log "Deploy path does not exist: ${DEPLOY_PATH}"
  exit 1
fi

cd "${DEPLOY_PATH}"

if [ ! -f "${COMPOSE_FILE}" ]; then
  log "docker compose file not found: ${DEPLOY_PATH}/${COMPOSE_FILE}"
  exit 1
fi

if ! configure_compose_cmd; then
  log "Neither accessible 'docker compose' nor accessible 'docker-compose' is available for project ${DEPLOY_PATH}"
  exit 1
fi

mkdir -p data models

log "Validating docker compose configuration"
"${COMPOSE_CMD[@]}" config -q

log "Building fresh images"
"${COMPOSE_CMD[@]}" build --pull

log "Restarting stack"
restart_stack

log "Current container status"
"${COMPOSE_CMD[@]}" ps

wait_for_health

log "Deployment completed successfully"
