#!/usr/bin/env bash
# Delete EVERYTHING the deployment created: the whole resource group
# (API, database and its data, logs). The code and results stay in the git repo,
# so deploy/azure/deploy.sh can rebuild it in minutes.
#
#   ./deploy/azure/teardown.sh
set -euo pipefail
RG="${RG:-rg-feedback-analyzer}"

az group show --name "$RG" --output none 2>/dev/null || { echo "Resource group $RG does not exist."; exit 0; }
echo "This permanently deletes resource group '$RG' and everything in it:"
az resource list --resource-group "$RG" --query "[].{name:name, type:type}" --output table
read -r -p "Type the group name to confirm: " answer
[ "$answer" = "$RG" ] || { echo "Cancelled."; exit 1; }
az group delete --name "$RG" --yes --no-wait
echo "Deletion started; it takes a few minutes. Check with: az group show -n $RG"
echo "The generated secrets in .env.azure are now unused; delete the file if you won't redeploy."
