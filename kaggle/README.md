# Running on Kaggle

Runs the benchmark in a private, CPU-only Kaggle notebook. `run_experiment.py` clones the repository, installs the `uv.lock`
environment, downloads data and checkpoints, runs, verifies and saves the state to `/kaggle/working/`.

> **Status:** validated on Kaggle on 2026-12-10. The integration test completed all 22 conditions in 11 min (peak RAM 3.0 GB), and
> a second session restored its state from a private Dataset and recomputed nothing. The full benchmark then ran in 17 parallel
> notebooks, all on the same CPU type. Secrets have not been exercised remotely.

## 1. Initial setup

1. **A phone-verified Kaggle account**, at <https://www.kaggle.com/settings>. Without it, notebooks have no internet access.
2. **A GitHub repository.** Public is the simplest option, since it needs no Secrets.
3. **CLI login**, in a terminal:

   ```bash
   alias kaggle='uvx --with six kaggle'   # CLI 2.2.5 does not declare its "six" dependency
   kaggle auth login
   ```

   Alternative: generate a token at <https://www.kaggle.com/settings/api> and save it to `~/.kaggle/access_token` (`chmod 600`).
4. **Your username:** replace `YOUR_KAGGLE_USERNAME` in `kernel-metadata.json`. If you work from a fork, also change
   `SETTINGS["repo"]` in `run_experiment.py`.

## 2. Commands

From the repository root, with `K=YOUR_KAGGLE_USERNAME/frozen-embedding-compression`:

```bash
kaggle kernels push -p kaggle                  # upload and start
kaggle kernels status $K                       # check the status
kaggle kernels logs -f $K                      # follow the log
kaggle kernels output $K -p kaggle_output -o   # download the results
```

The CLI uploads only `run_experiment.py`. The benchmark code comes from GitHub: **push your commit first**.

## 3. What to run

Edit `SETTINGS` before `push`. The default is the integration test: Climate Detection, Granite, 22 conditions, first fold.

| Field | Meaning |
|---|---|
| `ref` | branch, tag or full SHA (40 characters) |
| `datasets`, `encoders`, `methods`, `ratios`, `folds` | lists; `None` selects everything |
| `max_hours` | stops before the 12 h session limit and saves the state |
| `verify` | runs the tests and fails if any check does not pass |
| `github_secret`, `hf_secret` | names of Kaggle Secrets, never their values |
| `require_cpu` | text the CPU model must contain, such as `Xeon`; otherwise the notebook stops at once |

## 4. Outputs

| File | Contents |
|---|---|
| `fec_storage.tar` | complete state: processed data, embeddings, splits, metrics and predictions per condition |
| `results/` | tables, statistics, splits, predictions and logs, ready to read |
| `conditions.csv` | Macro-F1, accuracy, delta and time of each condition |
| `run_metadata.json` | commit, machine, checks, stage durations and peak RAM |
| `logs/kaggle.log` | full log |

The run succeeded if `outcome` is `complete` and every entry in `checks` is `true`. `incomplete` means time ran out: resume it. `wrong_cpu` means the notebook stopped on another CPU.
`failed` ends the notebook with an error, but the state is still saved.

## 5. Resuming

Kaggle's disk does not persist between sessions. The script looks for `fec_storage.tar` in `/kaggle/input/`, restores the state and
computes only what is missing. To provide it through a private Dataset:

```bash
mkdir -p kaggle_state && cp kaggle_output/fec_storage.tar kaggle_state/
cat > kaggle_state/dataset-metadata.json <<EOF
{"title": "Frozen Embedding State", "id": "YOUR_KAGGLE_USERNAME/frozen-embedding-state", "licenses": [{"name": "other"}]}
EOF
kaggle datasets create -p kaggle_state              # first time (private by default)
kaggle datasets version -p kaggle_state -m "session 2"   # afterwards
```

Then set `"dataset_sources": ["YOUR_KAGGLE_USERNAME/frozen-embedding-state"]` in `kernel-metadata.json` and `push` again.
Another option is to point `"kernel_sources"` to an earlier notebook.

Keep the Dataset private: it contains texts from the original datasets, which are subject to their own licenses.

### Several notebooks at once

`run_queue.py` splits the benchmark into private notebooks and keeps at most five running, the number of CPU sessions Kaggle has
been reported to allow per account. It starts the next one as soon as one ends and downloads the outputs to `kaggle_output/parallel/`.
Run it as a user service, so that closing the editor or terminal does not stop it:

```bash
mkdir -p kaggle_output
systemd-run --user --unit fec-queue --working-directory="$PWD" \
  -p StandardOutput=append:"$PWD/kaggle_output/queue.log" -p StandardError=append:"$PWD/kaggle_output/queue.log" \
  /usr/bin/python3 kaggle/run_queue.py --user YOUR_KAGGLE_USERNAME --require-cpu Xeon
tail -f kaggle_output/queue.log
```

- The commit must be on GitHub first. Running the same command again continues an interrupted queue (after a reboot, for example).
- `--require-cpu Xeon` makes a notebook stop within a minute if it lands on another CPU; the queue pushes it again 10 minutes later.
- `--jobs` selects notebooks by name. `JOBS` lists what was still missing on 2026-12-11.
- If the log keeps saying `no status`, the CLI login has probably expired: run `kaggle auth login --force`.

To merge the downloaded states and build the tables:

```bash
uv run python kaggle/merge_runs.py kaggle_output/parallel kaggle_output/merged
```

## 6. Credentials

| Credential | When | How |
|---|---|---|
| Kaggle | always | CLI login (step 1) |
| GitHub | only if the repository is private | fine-grained token with read access to *Contents* on that repository |
| Hugging Face | only for gated models; none in the current configuration | read token, with the model license accepted |

To use Secrets, create them in the notebook editor under **Add-ons > Secrets**, attach them to this notebook and put their names in
`SETTINGS`. There are reports that notebooks pushed through the CLI lose this attachment. If the script says a Secret is not
available, open the notebook on the website, attach the Secret and use **Save Version > Save & Run All**.

Tokens reach only the process that needs them, through environment variables. They never appear in the URL, the arguments or
`.git/config`, and they are replaced by `***` in every log.

## 7. Resources

- CPUs, RAM and disk are detected within the container limits. Extraction uses one thread per physical core.
- Reducers and classifier always use 1 thread, as in the protocol.
- The session had 4 logical CPUs (2 physical cores, Xeon 2.20 GHz) and 32 GB of RAM, and ran about twice as slow as the
  i5-13420H used for the cost estimate. Expect roughly 50 h for the full benchmark, that is, **about five
  sessions** in sequence, or roughly a quarter of that time with five notebooks in parallel.
- Sessions may land on different CPUs. To analyze timings, compare only records with the same `cpu` value.
