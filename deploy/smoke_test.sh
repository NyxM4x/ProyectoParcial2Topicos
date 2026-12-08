#!/usr/bin/env bash
# Comprueba un despliegue en marcha de punta a punta, sin enviar nada a Telegram.
#
# Uso:  APP_PASSWORD=... bash deploy/smoke_test.sh https://midominio.com
# Se ejecuta desde la raíz del repositorio (usa un video de tests/fixtures).
set -euo pipefail

BASE="${1:-https://localhost}"
USER_NAME="${APP_USER:-vigia}"
: "${APP_PASSWORD:?Definir APP_PASSWORD con la contraseña en texto}"
VIDEO=tests/fixtures/sample_video.mp4

# -k solo para localhost, donde el certificado es propio.
CURL=(curl -sS --max-time 600)
case "$BASE" in https://localhost*) CURL+=(-k) ;; esac
AUTH=(-u "$USER_NAME:$APP_PASSWORD")

fail() { echo "FALLA: $1" >&2; exit 1; }

for path in / /api/health; do
  code=$("${CURL[@]}" -o /dev/null -w '%{http_code}' "$BASE$path")
  [ "$code" = 401 ] || fail "$path sin contraseña respondió $code, se esperaba 401"
done
echo "OK: sin contraseña no entra"

"${CURL[@]}" "${AUTH[@]}" "$BASE/" | grep -q '<div id="app"' || fail "no llegó la web"
echo "OK: la web carga"

health=$("${CURL[@]}" "${AUTH[@]}" "$BASE/api/health")
grep -q '"model_loaded":true' <<<"$health" || fail "sin modelo: $health"
echo "OK: clasificador cargado"

modes=$("${CURL[@]}" "${AUTH[@]}" "$BASE/api/modes")
[ "$(grep -o '"available":true' <<<"$modes" | wc -l)" = 3 ] || fail "modos: $modes"
echo "OK: los tres modos disponibles"

prediction=$("${CURL[@]}" "${AUTH[@]}" -F "file=@$VIDEO" "$BASE/api/predict")
grep -q '"verdict":"' <<<"$prediction" || fail "predict: $prediction"
echo "OK: /predict analiza un video"

reply=$("${CURL[@]}" "${AUTH[@]}" -F "message=Analiza este video" -F "file=@$VIDEO" \
  "$BASE/api/agent/chat")
grep -q '"herramienta":"analizar_video"' <<<"$reply" || fail "el agente no analizó: $reply"
if grep -qE '"route":"error_' <<<"$reply"; then fail "el agente devolvió error: $reply"; fi
echo "OK: el agente analiza con el modelo de lenguaje"
echo "$reply"
