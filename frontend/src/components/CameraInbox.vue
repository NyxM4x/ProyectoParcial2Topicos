<script setup>
// Bandeja de los videos que llegan por la carpeta de cámaras. La persona mira y
// decide las alertas pendientes. Si la API tiene envío automático, las muy claras
// ya llegan como "Enviada" y la pantalla lo avisa.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useApi } from '../composables/useApi.js'

const REFRESH_MS = 5000
const STATES = {
  en_cola: 'En cola',
  analizando: 'Analizando',
  normal: 'Sin alerta',
  enviada: 'Enviada',
  rechazada: 'Rechazada',
  error: 'Revisar a mano',
}

const api = useApi()
const inbox = ref(null)
const error = ref('')
const drafts = ref({}) // texto corregido de cada alerta; el refresco no lo pisa
const deciding = ref('')
const decisionErrors = ref({})
let timer = null
let active = true

const pending = computed(() => inbox.value?.items.filter((item) => item.estado === 'pendiente') ?? [])
const others = computed(() =>
  (inbox.value?.items.filter((item) => item.estado !== 'pendiente') ?? []).slice(0, 8))

function time(iso) {
  return new Date(iso).toLocaleTimeString('es-BO', { hour: '2-digit', minute: '2-digit' })
}

async function load() {
  try {
    inbox.value = await api.agentInbox()
    for (const item of pending.value) drafts.value[item.id] ??= item.alerta.text
    error.value = ''
  } catch (cause) {
    error.value = cause.message
  }
}

// El siguiente refresco se agenda al terminar: si la API está ocupada
// analizando, las consultas no se amontonan.
async function poll() {
  await load()
  if (active) timer = setTimeout(poll, REFRESH_MS)
}

async function decide(item, decision) {
  deciding.value = item.id
  decisionErrors.value[item.id] = ''
  try {
    const text = decision === 'aprobar' ? drafts.value[item.id] : undefined
    await api.agentInboxDecide(item.id, decision, text)
    await load()
  } catch (cause) {
    decisionErrors.value[item.id] = cause.message
  } finally {
    deciding.value = ''
  }
}

onMounted(poll)
onUnmounted(() => {
  active = false
  clearTimeout(timer)
})
</script>

<template>
  <section v-if="inbox" class="card inbox" aria-labelledby="inbox-title">
    <div>
      <p class="eyebrow">Automático · carpeta por cámara</p>
      <h3 id="inbox-title">Bandeja de cámaras · {{ pending.length }} por decidir</h3>
      <p v-if="inbox.activa" class="muted">
        Los videos que dejes en <code>{{ inbox.carpeta }}/&lt;modo&gt;/&lt;cámara&gt;/</code> se
        analizan solos. Modo: peleas, interior o exterior.
      </p>
      <p v-if="inbox.activa && inbox.envio_automatico_desde" class="auto" role="note">
        Envío automático activado: desde {{ Math.round(inbox.envio_automatico_desde * 100) }}% de
        puntuación, la alerta sale sola a Telegram, sin revisión. Las demás sospechosas esperan tu
        decisión.
      </p>
      <p v-else-if="inbox.activa" class="muted">Nada se envía sin tu aprobación.</p>
      <p v-else class="muted">
        Vigilancia desactivada: define <code>WATCH_DIR=entrada</code> en .env y reinicia la API.
      </p>
    </div>

    <article v-for="item in pending" :key="item.id" class="item">
      <p><strong>{{ item.camara || item.modo }}</strong> · modo {{ item.modo }} ·
        {{ item.video }} · {{ time(item.recibido) }}</p>
      <video controls preload="metadata" :src="api.agentInboxVideoUrl(item.id)" />
      <p class="muted">Si no se reproduce, ábrelo en
        <code>{{ inbox.carpeta }}/recibidos/{{ item.archivo }}</code>.</p>
      <p v-if="item.detalle" class="muted">{{ item.detalle }}</p>
      <figure v-if="item.alerta.image" class="capture">
        <img :src="'data:image/jpeg;base64,' + item.alerta.image"
          alt="Captura del tramo con mayor puntuación" />
        <figcaption class="muted">
          Si apruebas, esta imagen se envía a Telegram junto con el mensaje.
        </figcaption>
      </figure>
      <label :for="'inbox-' + item.id">Mensaje para Telegram (puedes corregirlo)</label>
      <textarea :id="'inbox-' + item.id" v-model="drafts[item.id]" rows="9"
        :maxlength="item.alerta.image ? 1000 : 1500" />
      <div class="actions">
        <button type="button" class="button"
          :disabled="deciding === item.id || !drafts[item.id]?.trim()"
          @click="decide(item, 'aprobar')">Aprobar y enviar</button>
        <button type="button" :disabled="deciding === item.id"
          @click="decide(item, 'rechazar')">Rechazar</button>
      </div>
      <p v-if="decisionErrors[item.id]" class="error" role="alert">{{ decisionErrors[item.id] }}</p>
    </article>

    <ul v-if="others.length" class="history">
      <li v-for="item in others" :key="item.id">
        <strong>{{ STATES[item.estado] ?? item.estado }}</strong> · {{ item.camara || item.modo }} ·
        {{ item.video }}
        <template v-if="item.estado === 'normal'">
          · puntuación máxima {{ Math.round(item.analisis.puntuacion_maxima * 100) }}%
        </template>
        <small v-if="item.detalle">{{ item.detalle }}</small>
      </li>
    </ul>
  </section>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
</template>

<style scoped>
.inbox, .item { display: grid; gap: 10px; }
.inbox { margin-bottom: 18px; }
.inbox p, .inbox h3 { margin: 0; }
.auto { font-weight: 600; }
.item { border-top: 1px solid var(--border); padding-top: 12px; }
video { width: 100%; max-width: 480px; max-height: 300px; background: #000; border-radius: 8px; }
.capture { margin: 0; display: grid; gap: 4px; }
.capture img { width: 100%; max-width: 480px; border-radius: 8px; }
textarea { width: 100%; box-sizing: border-box; font: inherit; padding: 10px; border: 1px solid var(--border); border-radius: 8px; resize: vertical; }
.actions { display: flex; flex-wrap: wrap; gap: 8px; }
.history { list-style: none; margin: 0; padding: 12px 0 0; display: grid; gap: 6px; border-top: 1px solid var(--border); }
.history small { display: block; }
code { overflow-wrap: anywhere; }
</style>
