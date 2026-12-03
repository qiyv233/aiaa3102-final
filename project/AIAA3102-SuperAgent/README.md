# AIAA 3102 · Classification SuperAgent

The same entry point reads a task contract, selects a classifier from training evidence and predicts from a locked model. The released checkpoints are ready for prediction. Both include preprocessing. The headline checkpoint also needs the separately provisioned official Qwen encoder.

## Contents

- `main.py` exposes `solve`, `predict` and `verify`.
- `results/headline` and `results/coupon` contain the final calibrated model, lock, scored public predictions and results.
- `logs` holds the complete released training trial logs, group partitions, out-of-fold probabilities, freeze record and measured encoder calls.
- `evidence/confidence.json` contains public accuracy intervals, paired comparisons, reliability bands and probability scores.
- `development` provides the transfer tests and DeepSeek search and adjudication evidence. These trials used training splits; they did not replace either released classifier.

## Environment

Use Python 3.11 in a virtual environment. From the extracted package root:

```text
python -m pip install -r requirements.txt
python -B main.py verify
```

For the headline task, install the encoder dependencies in the encoder interpreter (which may be separate from the classifier environment):

```text
python -m pip install transformers==4.57.1 tokenizers==0.22.2 safetensors==0.8.0 torch numpy filelock
python -B tools/fetch_encoder.py --dest runtime/qwen
```

The official Qwen3-Embedding-0.6B files are approximately 1.2 GB. A preprovisioned copy matching all four hashes in `tools/encoder-files.json` also works. Both models and tokenization stay local for headline prediction. Add --require-encoder to a paired-text solve when the experiment requires the Qwen candidate. The run then verifies complete grouped ranking predictions for that candidate before locking a result. For a development replay, generate a config and set these environment variables in PowerShell:

```powershell
python -B tools/configure_encoder.py --model-dir runtime/qwen --output runtime/encoder.json --rate 5 --price-source https://help.aliyun.com/zh/open-search/ai-search-open-platform/billing-methods-and-billing-items
$env:AIAA_PAIR_ENCODER_CONFIG = (Resolve-Path runtime/encoder.json).Path
$env:AIAA_BUDGET_DB = Join-Path (Resolve-Path runtime).Path 'budget.sqlite3'
```

Use `--python` for a separate encoder interpreter. Use --course-accounting on formal solve and predict runs. A configured encoder must use the evaluation phase and the required price date. Development and evaluation phase entries are separate. Use the same ledger across training and prediction. For course accounting, supply the verified historical standard rate, source and `--price-date 2026-10-21`. The recorded rate of 5 RMB per million input tokens is an upper-tier development estimate. The exact mainland rate effective on the course date remains unverified.

## Use the released models

```text
python -B main.py predict --run results/headline --input headline_features.csv --output headline_predictions.csv
python -B main.py predict --run results/coupon --input C_features.npy --output coupon_predictions.csv
```

Use the released field order from `logs/<task>/task.json`. The packaged coupon solution accepts the trusted course NumPy object-array format or a CSV with the declared feature names. The headline CSV uses the ordered columns headline_A and headline_B. The default CSV contains the predicted label and probabilities. Pass the supplied sample submission with `--template` when the grader specifies a submission layout. Use a fresh prediction path.

## Develop a classifier from new materials

```text
python -B main.py solve --data task_directory --out run_directory --planner required
python -B main.py predict --run run_directory --input supplied_features.csv --output predictions.csv
```

`solve` accepts a directory or supported ZIP. If a release contains multiple independent tasks, use `--readme relative/path/README.md` to identify the material to read. To use the official coupon object array, add `--trust-object-features` only for trusted data. The documented default is three additional trials and a 5,400-second primary-search allowance. The default training policy requires a campus DeepSeek proposal and a successful grouped-fold score before publishing a model, including when the primary model already beats the class prior. Inspect planner-status.json, reserve/events.jsonl and reserve/receipts.jsonl to link an action, a score, a returned model and a billed request ID. Explicit --planner local runs offline. Explicit --planner reserve-only reproduces the earlier conditional policy and permits a recorded local fallback. The supplied checkpoints and their historical public scores predate this orchestration correction. Running predict with an existing checkpoint performs inference only. On Windows, build the included helper source with the .NET Framework C# compiler:

```powershell
$csc = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
& $csc /nologo /target:winexe /out:CampusApi.exe /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Net.Http.dll /r:System.Web.Extensions.dll /r:System.Security.dll .\tools\CampusApi.cs
$env:AIAA_CAMPUS_HELPER = (Resolve-Path CampusApi.exe).Path
```

Open the helper once to save the campus credential under the current Windows user. Provision credentials, weights and pricing before an unattended run. In required mode a missing helper, missing receipt or failed planner stops the run before publication. A task with unsupported data or an unidentifiable metric may stop at intake.

## Reproduce the statistical analysis

```text
python -B tools/confidence.py --course-archive final_project_tasks.zip --output check-confidence.json
```

This verifies the course archive fingerprint, reads only the released public validation members, and computes the report's paired comparisons. The two reference prediction files come from the earlier lexical/style and profile-response complete runs on the same ordered public rows. The included training core matches the version hash from both cold runs. Confidence intervals use 5,000 group bootstrap samples, seed 31021203; these describe variability on the public sample and do not include retraining variance.

The included result files are public validation predictions. Course test files were kept sealed. The older submission package belongs to a different freeze.

Official encoder weights and model card: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B . Development source excerpts under development/source document the study orchestration; the executable submission entry point is main.py.

## December 3 replay

The public replay results and per-task planner receipts are in [the recorded run](../运行记录/20261203-185802-750756/). For the accompanying report, use [report.pdf](report.pdf). Course test accuracy and historical encoder price verification remain pending. The report refers to the local accounting database; the GitHub snapshot provides the corresponding [ledger export](../运行记录/20261203-185802-750756/usage-export.json).
