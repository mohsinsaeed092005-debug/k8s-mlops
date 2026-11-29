#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAMESPACE="mlops"
POD="$(kubectl -n "$NAMESPACE" get pods -l app=iris-serving -o jsonpath='{.items[0].metadata.name}')"

if [[ -z "$POD" ]]; then
  echo 'No running Iris-serving pod found in namespace mlops.' >&2
  exit 1
fi

kubectl cp "$PROJECT_DIR/scripts/export_vercel_model.py" "$NAMESPACE/$POD:/tmp/export_vercel_model.py"
kubectl -n "$NAMESPACE" exec "$POD" -- python /tmp/export_vercel_model.py \
  --model-uri models:/iris-model@production \
  --tracking-uri http://mlflow.mlops.svc.cluster.local:5000 \
  --output /tmp/iris_vercel_forest.json
kubectl cp "$NAMESPACE/$POD:/tmp/iris_vercel_forest.json" "$PROJECT_DIR/models/iris_vercel_forest.json"
echo "Updated Vercel model from the current MLflow production alias: $PROJECT_DIR/models/iris_vercel_forest.json"
