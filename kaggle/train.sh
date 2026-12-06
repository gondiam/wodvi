#!/bin/sh
# Entrena el detector en una T4 de Kaggle (unas 5 veces más rápido que en el Mac) y deja web/models/ listo.
#   kaggle/train.sh [épocas]    # 50 por defecto, como train.py
# Sube data/coco como dataset privado, lanza kaggle/run.py, espera a que acabe (la cola de Kaggle puede tardar
# horas), baja el mejor checkpoint a out/rfdetr/ y exporta con train.py 0. Necesita ~/.kaggle con el token.
# Ojo con los vídeos del box: sus frames también se suben; hace falta el permiso de quien salga en ellos.
set -eu
user=${KAGGLE_USER:-gonzalodazamor}
kg() { uvx --with six kaggle "$@"; }
cd "$(dirname "$0")/.."

printf '{"title": "wodvi-coco", "id": "%s/wodvi-coco", "licenses": [{"name": "unknown"}]}\n' "$user" \
  > data/coco/dataset-metadata.json
date +%s > data/coco/version.txt
if kg datasets status "$user/wodvi-coco" > /dev/null 2>&1; then
  kg datasets version -p data/coco -r zip -d -m "$(date '+%F %R')"
else
  kg datasets create -p data/coco -r zip
fi
# un kernel lanzado mientras Kaggle procesa la versión nueva arranca sin dataset: esperar a que la sirva
tmp=$(mktemp -d)
until kg datasets download "$user/wodvi-coco" -f version.txt -p "$tmp" -o -q > /dev/null 2>&1 &&
  cmp -s "$tmp/version.txt" data/coco/version.txt; do sleep 30; done

dir=$(mktemp -d)
sed "s/^EPOCHS = .*/EPOCHS = ${1:-50}/" kaggle/run.py > "$dir/run.py"
cat > "$dir/kernel-metadata.json" <<JSON
{"id": "$user/wodvi-train", "title": "wodvi-train", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$user/wodvi-coco"], "kernel_sources": [], "competition_sources": []}
JSON
kg kernels push -p "$dir" --accelerator NvidiaTeslaT4

until s=$(kg kernels status "$user/wodvi-train" 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL"; do sleep 60; done
echo "$s"
echo "$s" | grep -q COMPLETE || exit 1
rm -rf out/kaggle out/rfdetr/checkpoint_best_total.pth  # que nunca se exporte un checkpoint viejo
kg kernels output "$user/wodvi-train" -p out/kaggle -o --file-pattern '.*checkpoint_best_total\.pth'
mkdir -p out/rfdetr
mv "$(find out/kaggle -name checkpoint_best_total.pth)" out/rfdetr/
uv run python train.py 0
