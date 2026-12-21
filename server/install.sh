#!/bin/bash
# One-time install on an Ubuntu server:  sudo bash server/install.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
apt-get update -y
apt-get install -y python3 calculix-ccx docker.io openssl
docker pull simvia/code_aster:stable
mkdir -p /opt/cad-solver
cp -r "$ROOT/solver" "$ROOT/server" /opt/cad-solver/
if [ ! -f /etc/cad-solver.env ]; then
  (umask 077; echo "SOLVER_TOKEN=$(openssl rand -hex 24)" > /etc/cad-solver.env)
fi
cat > /etc/systemd/system/cad-solver.service <<UNIT
[Unit]
Description=CAD solver server
After=network.target docker.service
[Service]
EnvironmentFile=/etc/cad-solver.env
ExecStart=/usr/bin/python3 /opt/cad-solver/server/server.py
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable cad-solver
systemctl restart cad-solver
echo "Done. Your app token:"; cat /etc/cad-solver.env
echo "The server listens on 127.0.0.1:8080. Put an HTTPS proxy (e.g. Caddy) in front of it."
