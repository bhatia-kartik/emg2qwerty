import subprocess
import sys
from pathlib import Path
from datetime import datetime

EPOCHS = 40
BATCH_SIZE = 32
NUM_WORKERS = 4

experiments = [
    ("tds_conv_ctc", "log_spectrogram"),
    ("cnn_lstm_ctc", "aug_none"),
    ("cnn_lstm_ctc", "aug_noise"),
    ("cnn_lstm_ctc", "aug_channel_dropout"),
    ("cnn_lstm_ctc", "aug_freq_gain"),
    ("cnn_lstm_ctc", "aug_time_stretch"),
    ("cnn_lstm_ctc", "aug_all"),
]

# Check that all configurations exist
for model, aug in experiments:
    assert Path(f"config/model/{model}.yaml").exists(), model
    assert Path(f"config/transforms/{aug}.yaml").exists(), aug

for i, (model, aug) in enumerate(experiments, 1):

    output_dir = Path(
        f"logs/{model}_{aug}_{EPOCHS}"
    ).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    if (output_dir / "completed.txt").exists():
        print(f"Skipping completed: {model}, {aug}")
        continue

    print("\n" + "=" * 60)
    print(f"Experiment {i}/{len(experiments)}")
    print(f"Model: {model}")
    print(f"Augmentation: {aug}")
    print(f"Started: {datetime.now()}")
    print("=" * 60, flush=True)

    command = [
        sys.executable, "-u", "-m", "emg2qwerty.train",
        "user=single_user",
        f"model={model}",
        f"transforms={aug}",
        "trainer.accelerator=gpu",
        "trainer.devices=1",
        f"trainer.max_epochs={EPOCHS}",
        f"batch_size={BATCH_SIZE}",
        f"num_workers={NUM_WORKERS}",
        "seed=1501",
        "hydra.job.chdir=true",
        f"hydra.run.dir={output_dir}",
    ]

    with open(output_dir / "console.log", "a") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        process.wait()

    if process.returncode == 0:
        (output_dir / "completed.txt").write_text(
            str(datetime.now())
        )
        print(f"Completed: {model}, {aug}")
    else:
        print(f"FAILED: {model}, {aug}")

print("All experiments attempted.")
