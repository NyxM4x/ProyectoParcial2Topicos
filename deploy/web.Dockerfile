# Web compilada y servida por Caddy, que además pone HTTPS y contraseña.
FROM node:24-alpine AS build
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# La web llama a la API en su mismo dominio (/api): no hace falta tocar CORS.
RUN VITE_API_URL=/api npm run build

FROM caddy:2-alpine
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /web/dist /srv
