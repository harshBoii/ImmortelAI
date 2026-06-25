#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="$SCRIPT_DIR/results"
mkdir -p "$RESULTS_DIR"

API_URL="${API_URL:-http://localhost:8000}"

echo "============================================"
echo "  Custom Product — API Integration Test"
echo "============================================"
echo ""

PAYLOAD=$(cat <<'EOF'
{
  "companyId": "test-company-001",
  "companyDomain": "https://www.tryrobust.com",
  "session_id": "custom-product-test-001"
}
EOF
)

echo "▸ Endpoint: POST $API_URL/company/custom-product"
echo "▸ Source  : website (Tavily Extract)"
echo "▸ Domain  : https://www.tryrobust.com"
echo ""

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
INPUT_FILE="$RESULTS_DIR/run_${TIMESTAMP}_input.json"
OUTPUT_FILE="$RESULTS_DIR/run_${TIMESTAMP}_output.json"

echo "$PAYLOAD" | python3 -m json.tool > "$INPUT_FILE"
echo "💾 Input saved to $INPUT_FILE"
echo ""

echo "▸ Calling API (this may take a minute) ..."
echo ""

HTTP_CODE=$(curl -s -o "$OUTPUT_FILE" -w "%{http_code}" \
  -X POST "$API_URL/company/custom-product" \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD")

echo "▸ HTTP status: $HTTP_CODE"
echo ""

if [ "$HTTP_CODE" -ne 200 ]; then
  echo "❌ TEST FAILED — API returned HTTP $HTTP_CODE"
  echo ""
  echo "Response body:"
  cat "$OUTPUT_FILE"
  exit 1
fi

python3 -m json.tool "$OUTPUT_FILE" > "${OUTPUT_FILE}.tmp" && mv "${OUTPUT_FILE}.tmp" "$OUTPUT_FILE"

echo "💾 Output saved to $OUTPUT_FILE"
echo ""

python3 -c "
import json, sys

with open('$OUTPUT_FILE') as f:
    result = json.load(f)

product = result.get('customProduct', {})
extraction = result.get('extraction', {})

print('════════════════════════════════════════════')
print('                 RESULTS')
print('════════════════════════════════════════════')
print()
print(f'Name        : {product.get(\"name\", \"\")}')
print(f'Description : {(product.get(\"description\") or \"\")[:120]}...')
print(f'Product type: {product.get(\"productType\", \"\")}')
print(f'Source type : {extraction.get(\"sourceType\", \"\")}')
print(f'Raw length  : {extraction.get(\"rawContentLength\", 0)}')
print()

if product.get('name') and product.get('description'):
    print('✅ TEST PASSED — custom product structured successfully')
else:
    print('❌ TEST FAILED — missing name or description')
    sys.exit(1)
"
