#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <domain> <admin-email>" >&2
  exit 1
fi

DOMAIN=$1
ADMIN_EMAIL=$2

sudo apt update
sudo apt install -y nginx python3-certbot-nginx certbot apache2-utils

sudo mkdir -p /var/www/certbot
sudo chown www-data:www-data /var/www/certbot

CONFIG_SRC="$(dirname "$0")/../deploy/nginx/navilake.conf"
CONFIG_HTTP_SRC="$(dirname "$0")/../deploy/nginx/navilake_http.conf"
CONFIG_DST="/etc/nginx/sites-available/navilake.conf"

if [ ! -f "$CONFIG_SRC" ] || [ ! -f "$CONFIG_HTTP_SRC" ]; then
  echo "Expected config templates at $CONFIG_SRC and $CONFIG_HTTP_SRC" >&2
  exit 1
fi

echo "Configure HTTP basic auth credentials (prompted twice for password)."
read -rp "Basic auth username: " BASIC_AUTH_USER
if [ -z "$BASIC_AUTH_USER" ]; then
  echo "Username cannot be empty" >&2
  exit 1
fi
if sudo test -f /etc/nginx/.htpasswd; then
  sudo htpasswd /etc/nginx/.htpasswd "$BASIC_AUTH_USER"
else
  sudo htpasswd -c /etc/nginx/.htpasswd "$BASIC_AUTH_USER"
fi

sudo cp "$CONFIG_HTTP_SRC" "$CONFIG_DST"
sudo sed -i "s|example.your-domain.tld|$DOMAIN|g" "$CONFIG_DST"
sudo rm -f /etc/nginx/sites-enabled/default
sudo ln -sf "$CONFIG_DST" /etc/nginx/sites-enabled/navilake.conf

sudo nginx -t
sudo systemctl enable --now nginx
sudo systemctl reload nginx

if [ ! -d "/etc/letsencrypt/live/$DOMAIN" ]; then
  sudo certbot certonly --webroot -w /var/www/certbot -d "$DOMAIN" --email "$ADMIN_EMAIL" --agree-tos --no-eff-email --non-interactive
else
  echo "Certificate for $DOMAIN already exists, skipping issuance."
fi

sudo cp "$CONFIG_SRC" "$CONFIG_DST"
sudo sed -i "s|example.your-domain.tld|$DOMAIN|g" "$CONFIG_DST"

sudo nginx -t
sudo systemctl reload nginx

sudo systemctl enable certbot.timer
sudo systemctl start certbot.timer

sudo certbot renew --dry-run

echo "Nginx with HTTPS and basic auth configured for $DOMAIN"
