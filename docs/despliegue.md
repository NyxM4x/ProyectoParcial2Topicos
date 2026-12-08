# Desplegar Vigía en un servidor

Levanta tres servicios con Docker Compose:

| Servicio | Qué hace | ¿Visible desde fuera? |
|---|---|---|
| `web` | Caddy: sirve la web, pone HTTPS y contraseña, y pasa `/api` a la API | Sí, puertos 80 y 443 |
| `api` | Clasificador y agente | No |
| `ollama` | Modelo de lenguaje `qwen2.5:3b` en CPU | No |

## Requisitos del servidor

- Linux de 64 bits (x86_64) con Docker y el plugin Compose.
- Para HTTPS: un dominio cuyo registro apunte a la IP del servidor y los puertos
  80 y 443 abiertos.
- No hace falta GPU.

> **Estado: todavía no se ha construido ni probado con Docker.** Falta ejecutar
> los contenedores en Linux antes de darlo por bueno.

El consumo de memoria y disco no está medido. Como estimación para elegir
servidor: 8 GB de RAM y 20 GB de disco libre.

## Pasos

```bash
git clone https://github.com/NyxM4x/ProyectoParcial2Topicos.git
cd ProyectoParcial2Topicos
cp .env.example .env

# Genera el hash de la contraseña (la pide dos veces)
docker run --rm -it caddy:2-alpine caddy hash-password
```

En `.env`, completar:

```ini
DOMAIN=vigia.ejemplo.com
APP_USER=vigia
APP_PASSWORD_HASH='el-hash-que-salio'    # con comillas simples
```

Y levantar:

```bash
docker compose up -d --build
docker compose ps
```

La primera vez tarda: construye las imágenes, descarga los pesos del
clasificador y el modelo de lenguaje (1,9 GB). La web queda en
`https://DOMAIN/#agente`.

Sin dominio, dejando `DOMAIN` sin definir, responde solo como
`https://localhost` en el propio servidor y el navegador avisa del certificado.
Sirve para probar, no para publicar.

## Comprobar que funciona

```bash
APP_PASSWORD='la-contraseña' bash deploy/smoke_test.sh https://vigia.ejemplo.com
```

Verifica que sin contraseña no se entra, que la web carga, que los tres modos
están disponibles y que el agente analiza un video. No envía nada a Telegram.

## Telegram

Poner `TELEGRAM_BOT_TOKEN` en `.env`, escribirle un mensaje al bot y ejecutar:

```bash
docker compose run --rm --no-deps api python scripts/telegram_chat_id.py
```

Copiar el `TELEGRAM_CHAT_ID` en `.env` y aplicar con `docker compose up -d`.

## Operación

```bash
docker compose logs -f api      # ver errores
git pull && docker compose pull --ignore-buildable && docker compose up -d --build    # actualizar
docker compose down             # apagar (conserva modelo, certificado y registro)
```

El registro del agente (incluye lo que escribe cada persona) queda en el volumen
`logs`: `docker compose exec api cat logs/agent.jsonl`.

## Límites antes de usarlo en serio

- Es una demostración: las conversaciones viven en memoria y se pierden al
  reiniciar, y se guardan como máximo 10.
- Un solo proceso en CPU: los análisis simultáneos se esperan entre sí.
- Una única contraseña para todos y sin límite de intentos: usar una larga.
- Los videos que se suben llegan al servidor. Si muestran a personas reales,
  hay que tener permiso para tratarlos.
- Los modos `interior` y `exterior` usan datos **CC BY-NC 4.0**: no sirven para
  un uso comercial.
- El clasificador se equivoca a menudo (ver [`informe.md`](informe.md)): no
  puede ser el único control de seguridad de un lugar.
