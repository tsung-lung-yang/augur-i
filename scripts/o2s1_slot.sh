#!/usr/bin/env bash
# LOG-024: O2 on seed 1 in the time C4 leaves free. LOG-031: with AUGUR_O2S1_FORCE=1 it runs before C4. Runs only if c4slot1 did not run C4
# (its marker says "not-run") and training plus the offline test can end before the freeze.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/pilot2/cslots
mk=runs/pilot2/cslots/o2s1slot.done
c4=runs/pilot2/cslots/c4slot1.done
FREEZE=${AUGUR_FREEZE:-"2026-12-04 18:00"}
NEED_H=${AUGUR_O2S1_H:-9.5}
skip() { echo "$(date '+%Y-%m-%d %H:%M') not-run: $1" > "$mk"; echo "o2s1slot: $1; O2 seed 1 after 2026-12-05 (LOG-023)"; exit 0; }
if [ "${AUGUR_O2S1_FORCE:-0}" != "1" ]; then  # LOG-031: forced, it runs before C4 regardless of C4
  [ -f "$c4" ] || skip "c4slot1 marker missing"
  grep -q "not-run" "$c4" || skip "C4 used its slot"
fi
end=$(( $(date +%s) + ${NEED_H%.*} * 3600 + 1800 ))
[ "$end" -le "$(date -d "$FREEZE" +%s)" ] || skip "would end after the freeze ($FREEZE)"
out=runs/train/pilot2/o2_t5mix_s1
ck=$out/checkpoints/030000/pretrained_model
if [ ! -f "$ck/model.safetensors" ]; then
  [ -d "$out" ] && mv "$out" "$out.partial_$(date +%m%d_%H%M%S)"
  env -u HF_HUB_OFFLINE AUGUR_TARGET=t5 AUGUR_MODE=tt AUGUR_CACHE="$HOME/augur/data/foresight_cache" \
      AUGUR_INIT=runs/pretrain/t5_hr_s0/final.pt AUGUR_MIX_TRUE=0.5 \
      python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true --policy.push_to_hub=false \
      --policy.use_amp=true --dataset.repo_id=lerobot/libero --dataset.video_backend=torchcodec --batch_size=32 \
      --log_freq=100 --num_workers=8 --wandb.enable=false --steps=30000 --save_freq=30000 --seed=1 --output_dir=$out
fi
o=runs/o2/t5mix_s1
if [ ! -f "$o/done" ]; then
  rm -rf "$o"
  env -u HF_HUB_OFFLINE python scripts/o1_test.py --ckpt "$ck" --out "$o"
fi
echo "$(date '+%Y-%m-%d %H:%M') ran o2_t5mix_s1" > "$mk"
echo "o2s1slot: finished"
