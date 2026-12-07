#!/bin/bash

# Runs the bidirectional LSTM once per augmentation config, one after another.
# Start it from a terminal where conda activate emg2qwerty is already done:
# systemd-inhibit --what=sleep:idle --why=“LSTM aug queue” bash run_aug_queue.sh

cd "$(dirname "$0")"   # the repo folder (where this script lives)

# Same settings as the bidirectional LSTM run (bi, h256, 3 layers, 40 epochs, clipping)
COMMON="model=lstm_ctc user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 +trainer.gradient_clip_val=1.0"

# One run per augmentation config (edit this list to add/remove runs)
CONFIGS="aug_none aug_noise aug_channel_dropout aug_freq_gain aug_time_stretch"

for cfg in $CONFIGS; do
run="lstm_bi_${cfg}"
echo "=== Starting ${run} at $(date) ==="
python -m emg2qwerty.train $COMMON transforms=${cfg}
hydra.run.dir=logs/${run} 2>&1 | tee "${run}.log"
mv "${run}.log" "logs/${run}/" 2>/dev/null
echo "=== Finished ${run} at $(date) ==="
done

echo "All augmentation runs finished at $(date)"
