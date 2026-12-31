# Forelab

Forelab lets you fine-tune [Amazon Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) on a single time series and compare its forecasts with the base model. The model and fonts are included. After setup, Forelab runs locally on your CPU without an internet connection or API key.

## Setup

After cloning the repository, open a terminal in the project folder and run these commands once. Skip this step if the project already has a working virtual environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run your first experiment

1. On macOS, run `./Forelab.command` in the project folder. The browser opens the **Lab** with the sample results or your most recent experiment.
2. Start with the sample or select **Import CSV**. Click the file name to preview the first few rows. Check **Time column** and **Target**.
3. Select **Run experiment**. Try the defaults first, then change one setting at a time, such as the learning rate or number of epochs.
4. Open **Validation** to compare both models with the actual values. Use **History** to compare runs on the same data and horizon. Select **Forecast** to see predictions beyond the latest observation.
5. To stop the server, press Ctrl+C in the terminal. Closing the browser tab leaves the server running.

The default address is [127.0.0.1:8765](http://127.0.0.1:8765). To use a different port, run `.venv/bin/python app.py --port 8766 --open`.

## Prepare your data

The [sample file](example/data.csv), shown as `visitors.csv`, contains 720 hourly observations from a fictional store. Its columns are `Time` and `Visitors`.

- Use a CSV or TSV file up to 10 MB, encoded as UTF-8 or CP949. Put the column names in the first row.
- Use one row per observation. Forelab forecasts only the numeric column you select as the target.
- Use timestamps such as `2026-06-01 08:00`. Forelab sorts the rows by time and checks for duplicates and irregular intervals.
- Select **Row number** to keep the original file order and label forecasts by row number. This works for data without timestamps or with gaps such as skipped weekends.
- Resolve missing values before importing. The minimum row count is **context length + 2 × horizon**, or 144 rows with the defaults. Forelab adjusts the settings for shorter files when possible. More rows give the model more windows to learn from.

## Settings

| Setting | Default | Range | What it controls |
|---|---:|---:|---|
| Context length | 96 | 16–2,048 | Past observations used for each forecast |
| Horizon | 24 | 1–64 | Steps predicted in one forecast |
| Learning rate | 0.0001 | 0.000001–0.001 | Size of each weight update |
| Epochs | 3 | 1–30 | Passes through the training windows |
| Batch size | 32 | 4, 8, 16, 32, 64 | Training windows per weight update |

## Training and validation

Each experiment starts from the original model weights. Forelab freezes the backbone and trains only the forecast head (`output_patch_embedding`) using AdamW and quantile loss. It creates training windows one row apart. If there are more than 512 windows, it samples 512 evenly across the training period. The shuffle seed is 42. **Training details** shows the loss for each epoch.

Forelab reserves the last horizon for validation. With the hourly sample and a horizon of 24, both models predict the final 24 hours using only earlier observations. Forelab compares each model’s median forecast with the actual values. It then uses the latest observations, including the validation period, to forecast the next 24 hours without retraining.

The shaded band shows the fine-tuned model’s estimated 10th to 90th percentiles. Actual coverage varies by dataset.

Lower validation errors are better. Arrows show the percentage change from the base model.

- **MAE** is the mean absolute error in the target’s units.
- **RMSE** is the root mean squared error. It gives larger errors more weight.
- **MAPE** is the mean absolute percentage error. It excludes observations with an actual value of zero.

Each run evaluates one validation period. After choosing settings, check how the model performs on fresh data.

## Save and reuse results

Forelab saves a complete copy of the imported file, the settings, results and trained head in `local/runs/<run-id>/`. Deleting a run in **History** removes its saved files. Your original file stays intact.

Use **Export results** to download validation and future predictions as CSV, settings and metrics as JSON, or the trained head as a Safetensors file.

Run the following example from the project folder using `.venv/bin/python`. To reuse your own head, point `run` to its saved folder. For new observations, change the CSV path and match the column names, sampling interval and units used during training.

```python
import json
from pathlib import Path

from forecast import predict
from series_data import prepare, read_table

run = Path("example")  # Or Path("local/runs/<run-id>")
cfg = json.loads((run / "result.json").read_text(encoding="utf-8"))
table = read_table((run / "data.csv").read_bytes())
series = prepare(table, cfg["data"]["time"], cfg["data"]["target"])
result = predict(
    series.values,
    context=cfg["params"]["context"],
    horizon=cfg["params"]["horizon"],
    checkpoint=run / "head.safetensors",
)
print(result["tuned"])
```

## Development

[forecast.py](forecast.py) handles training and prediction. [series_data.py](series_data.py) reads files and generates the sample. [app.py](app.py) serves the local API.

Run the tests with `.venv/bin/python -m unittest discover -s tests`.

## Model and licenses

Forelab uses the unmodified `config.json` and `model.safetensors` files from [this Chronos-Bolt Tiny revision](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095). The repository includes the [Apache 2.0 license](models/chronos-bolt-tiny/LICENSE.txt) and the [Pretendard font license](static/fonts/OFL.txt).
