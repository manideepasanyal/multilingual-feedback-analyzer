#!/usr/bin/env bash
# Deploy the feedback analyzer to Azure Container Apps with a managed PostgreSQL.
#
# Everything goes into ONE resource group, so deploy/azure/teardown.sh removes it all.
# Re-running updates the existing resources (new image, same database).
#
# Needs: az CLI logged in (az login), docker with buildx, gh CLI logged in (for ghcr.io),
#        ANTHROPIC_API_KEY in .env. Generated secrets are stored in .env.azure (git-ignored).
#
#   ./deploy/azure/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

RG="${RG:-rg-feedback-analyzer}"
# EU region, so customer data stays in the EU (GDPR). On a Free Trial subscription the
# small PostgreSQL size was refused in Germany West Central and West Europe (no sizes offered)
# and in Sweden Central and North Europe (all zones), and accepted in France Central zone 1.
LOCATION="${LOCATION:-francecentral}"
PG_ZONE="${PG_ZONE:-1}"
APP="feedback-analyzer"
ENV_NAME="cae-feedback-analyzer"
GH_USER="$(gh api user --jq .login)"
IMAGE="ghcr.io/${GH_USER}/feedback-analyzer:$(git rev-parse --short HEAD)"

# --- Secrets: Claude key from .env; generate the rest once and keep them in .env.azure --------
ANTHROPIC_API_KEY="$(grep -E '^ANTHROPIC_API_KEY=' .env | cut -d= -f2-)"
[ -n "$ANTHROPIC_API_KEY" ] || { echo "ANTHROPIC_API_KEY missing in .env"; exit 1; }
if [ ! -f .env.azure ]; then
  umask 077
  {
    echo "PG_SERVER=pg-feedback-$(openssl rand -hex 3)"      # must be globally unique
    echo "PG_PASSWORD=$(openssl rand -base64 24 | tr -d '/+=')"
    echo "APP_API_KEY=$(openssl rand -hex 24)"                 # give this to callers of the API
  } > .env.azure
  echo "Generated secrets in .env.azure (not printed, git-ignored)."
fi
# shellcheck disable=SC1091
source .env.azure
DATABASE_URL="postgresql://feedback:${PG_PASSWORD}@${PG_SERVER}.postgres.database.azure.com:5432/feedback?sslmode=require"

echo "== 1/5 Image: build for linux/amd64 (cloud machines are x86) and push to ghcr.io"
gh auth token | docker login ghcr.io -u "$GH_USER" --password-stdin >/dev/null
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .

echo "== 2/5 Resource group in $LOCATION (and register the services a new subscription must enable)"
for namespace in Microsoft.DBforPostgreSQL Microsoft.App Microsoft.OperationalInsights; do
  az provider register --namespace "$namespace" --wait --output none
done
# A group's own region is only metadata; an existing group is reused wherever it lives.
[ "$(az group exists --name "$RG")" = "true" ] || az group create --name "$RG" --location "$LOCATION" --output none

echo "== 3/5 PostgreSQL Flexible Server (Burstable B1ms, 32 GB, zone $PG_ZONE) and database"
if ! az postgres flexible-server show -g "$RG" -n "$PG_SERVER" --output none 2>/dev/null; then
  az postgres flexible-server create -g "$RG" -n "$PG_SERVER" --location "$LOCATION" --zone "$PG_ZONE" \
    --tier Burstable --sku-name Standard_B1ms --storage-size 32 --version 17 \
    --admin-user feedback --admin-password "$PG_PASSWORD" \
    --public-access 0.0.0.0 --yes --output none   # 0.0.0.0 = allow Azure services, not the internet
fi
if ! az postgres flexible-server db show -g "$RG" --server-name "$PG_SERVER" --name feedback --output none 2>/dev/null; then
  az postgres flexible-server db create -g "$RG" --server-name "$PG_SERVER" --name feedback --output none
fi

echo "== 4/5 Container Apps environment (with Log Analytics for the JSON logs)"
az extension add --name containerapp --upgrade --only-show-errors --output none
if ! az containerapp env show -g "$RG" -n "$ENV_NAME" --output none 2>/dev/null; then
  az containerapp env create -g "$RG" -n "$ENV_NAME" --location "$LOCATION" --output none
fi

echo "== 5/5 Container App (0-1 replicas; secrets referenced, never baked in)"
SECRETS=(anthropic-key="$ANTHROPIC_API_KEY" database-url="$DATABASE_URL" app-api-keys="$APP_API_KEY")
ENV_VARS=(ANTHROPIC_API_KEY=secretref:anthropic-key DATABASE_URL=secretref:database-url
          APP_API_KEYS=secretref:app-api-keys APP_DAILY_MODEL_CALLS=200 APP_RATE_LIMIT_PER_MINUTE=30)
if ! az containerapp show -g "$RG" -n "$APP" --output none 2>/dev/null; then
  az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" --image "$IMAGE" \
    --target-port 8000 --ingress external --min-replicas 0 --max-replicas 1 \
    --cpu 0.5 --memory 1.0Gi --secrets "${SECRETS[@]}" --env-vars "${ENV_VARS[@]}" --output none
else
  az containerapp secret set -g "$RG" -n "$APP" --secrets "${SECRETS[@]}" --output none
  az containerapp update -g "$RG" -n "$APP" --image "$IMAGE" --set-env-vars "${ENV_VARS[@]}" --output none
fi

URL="https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
echo
echo "Deployed $IMAGE"
echo "URL: $URL   (docs: $URL/docs)"
echo "Smoke test: SMOKE_API_KEY=\$(grep APP_API_KEY .env.azure | cut -d= -f2) python scripts/smoke_test.py $URL"
