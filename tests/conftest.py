"""Aísla las pruebas de la configuración de la máquina."""

import os

# Varias pruebas arrancan la aplicación completa. Sin esto, con WATCH_DIR en
# .env se pondrían a mover los videos de la carpeta real de cámaras. Una
# variable ya definida, aunque esté vacía, gana sobre .env.
os.environ["WATCH_DIR"] = ""
os.environ["WATCH_AUTO_SEND_THRESHOLD"] = ""
