<script setup>
// Conversación con el agente y bandeja de cámaras. Una alerta solo se envía
// cuando la persona pulsa "Aprobar y enviar" (Human in the loop).
import { onMounted, ref } from 'vue'
import CameraInbox from '../components/CameraInbox.vue'
import { useApi } from '../composables/useApi.js'

const ROUTES = {
  alerta_pendiente: 'Alerta preparada',
  analisis: 'Análisis del video',
  detalle_analisis: 'Sobre el último análisis',
  metricas: 'Confiabilidad',
  pedir_informacion: 'Falta información',
  fuera_de_alcance: 'Fuera de alcance',
  error_prediccion: 'Falló la predicción',
  error_llm: 'Falló el modelo de lenguaje',
  limite: 'Límite de pasos',
  respuesta_directa: 'Respuesta',
}
const EXAMPLES = [
  'Analiza este video',
  '¿En qué segundos lo marcaste?',
  '¿Qué tan confiable es el clasificador?',
  '¿Quién es la persona del video?',
]

const api = useApi()
const status = ref(null)
const message = ref('')
const file = ref(null)
const fileInput = ref(null)
const sentFile = ref(null)
const sessionId = ref('')
const turns = ref([])
const loading = ref(false)
const error = ref('')

onMounted(async () => {
  try {
    status.value = await api.agentStatus()
  } catch {
    status.value = null
  }
})

function replacePendingAlerts() {
  // El backend descarta la alerta anterior al analizar o cambiar de video.
  for (const turn of turns.value) {
    if (turn.alert?.status === 'pendiente') turn.alert.status = 'reemplazada'
  }
}

async function send() {
  const text = message.value.trim()
  if (!text || loading.value) return
  const attached = file.value !== sentFile.value ? file.value : null
  loading.value = true
  error.value = ''
  try {
    const response = await api.agentChat(text, sessionId.value, attached)
    // Si cambió la sesión (API reiniciada), hay que volver a mandar el video.
    const sessionLost = sessionId.value && response.session_id !== sessionId.value
    sessionId.value = response.session_id
    sentFile.value = sessionLost && !attached ? null : file.value
    if (attached || response.analysis) replacePendingAlerts()
    turns.value.push({
      ...response,
      user: text,
      video: attached?.name,
      draft: response.alert?.text ?? '',
      deciding: false,
      decisionError: '',
    })
    message.value = ''
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

async function decide(turn, decision) {
  turn.deciding = true
  turn.decisionError = ''
  try {
    const text = decision === 'aprobar' ? turn.draft : undefined
    turn.alert = await api.agentDecide(turn.alert.id, sessionId.value, decision, text)
    turn.draft = turn.alert.text
  } catch (cause) {
    turn.decisionError = cause.message
  } finally {
    turn.deciding = false
  }
}

function reset() {
  turns.value = []
  sessionId.value = ''
  message.value = ''
  error.value = ''
  file.value = null
  sentFile.value = null
  if (fileInput.value) fileInput.value.value = ''
}
</script>

<template>
  <section class="tab-content agent">
    <div class="section-heading">
      <div><p class="eyebrow">Asistente con aprobación humana</p><h2>Revisar con el agente</h2></div>
      <p v-if="status" class="muted">
        LLM {{ status.llm_model }} · máximo {{ status.max_herramientas }} herramientas ·
        Telegram {{ status.telegram_configurado ? 'configurado' : 'sin configurar' }}
      </p>
    </div>
    <p v-if="status && !status.telegram_configurado" class="banner" role="status">
      Telegram no está configurado: puedes preparar y rechazar alertas, pero no enviarlas.
    </p>

    <CameraInbox />

    <ol v-if="turns.length" class="turns" aria-live="polite">
      <li v-for="(turn, index) in turns" :key="index">
        <p class="user">{{ turn.user }}<small v-if="turn.video"> · {{ turn.video }}</small></p>
        <div class="card answer">
          <p class="eyebrow">{{ ROUTES[turn.route] ?? turn.route }}</p>
          <p>{{ turn.reply }}</p>

          <div v-if="turn.alert" class="alert-box">
            <figure v-if="turn.alert.image" class="capture">
              <img :src="'data:image/jpeg;base64,' + turn.alert.image"
                alt="Captura del tramo con mayor puntuación" />
              <figcaption v-if="turn.alert.status === 'pendiente'" class="muted">
                Si apruebas, esta imagen se envía a Telegram junto con el mensaje.
              </figcaption>
            </figure>
            <label :for="'alert-' + index">Mensaje para Telegram (puedes corregirlo)</label>
            <textarea :id="'alert-' + index" v-model="turn.draft" rows="9"
              :maxlength="turn.alert.image ? 1000 : 1500"
              :disabled="turn.alert.status !== 'pendiente'" />
            <div v-if="turn.alert.status === 'pendiente'" class="actions">
              <button type="button" class="button" :disabled="turn.deciding || !turn.draft.trim()"
                @click="decide(turn, 'aprobar')">Aprobar y enviar</button>
              <button type="button" :disabled="turn.deciding"
                @click="decide(turn, 'rechazar')">Rechazar</button>
            </div>
            <p v-else role="status"><strong>Alerta {{ turn.alert.status }}.</strong></p>
            <p v-if="turn.decisionError" class="error" role="alert">{{ turn.decisionError }}</p>
          </div>

          <details v-if="turn.trace.length">
            <summary>Herramientas ejecutadas ({{ turn.trace.length }})</summary>
            <pre v-for="(step, i) in turn.trace" :key="i">{{ step.herramienta }} {{ JSON.stringify(step.argumentos) }}
→ {{ JSON.stringify(step.resultado) }}</pre>
          </details>
        </div>
      </li>
    </ol>

    <form class="card composer" @submit.prevent="send">
      <label for="agent-video">Video (.mp4, .avi o .mov)</label>
      <input id="agent-video" ref="fileInput" type="file" accept=".mp4,.avi,.mov"
        @change="file = $event.target.files[0] ?? null" />
      <label for="agent-message">¿Qué quieres que haga?</label>
      <textarea id="agent-message" v-model="message" rows="2" maxlength="1000"
        @keydown.enter.exact.prevent="send" />
      <div class="actions">
        <button type="submit" class="button" :disabled="loading || !message.trim()">Enviar</button>
        <button v-for="example in EXAMPLES" :key="example" type="button" @click="message = example">{{ example }}</button>
        <button type="button" :disabled="loading" @click="reset">Nueva conversación</button>
      </div>
      <p v-if="loading" class="loading-line" role="status"><span class="spinner" /> El agente está decidiendo…</p>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </form>
  </section>
</template>

<style scoped>
.turns { list-style: none; padding: 0; display: grid; gap: 18px; }
.user { justify-self: end; width: fit-content; margin: 0 0 8px auto; padding: 8px 14px; border-radius: 14px; background: #d7e7c5; }
.answer, .composer, .alert-box { display: grid; gap: 10px; }
.answer p { margin: 0; }
.alert-box { border-top: 1px solid var(--border); padding-top: 12px; }
.capture { margin: 0; display: grid; gap: 4px; }
.capture img { width: 100%; max-width: 480px; border-radius: 8px; }
textarea { width: 100%; box-sizing: border-box; font: inherit; padding: 10px; border: 1px solid var(--border); border-radius: 8px; resize: vertical; }
.actions { display: flex; flex-wrap: wrap; gap: 8px; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: .8rem; background: #eef2e8; padding: 10px; border-radius: 8px; }
</style>
