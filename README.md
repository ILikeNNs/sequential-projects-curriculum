# Sequential Projects Curriculum

A hands-on curriculum of seven projects on sequential data. It starts with classical
time series forecasting and works up through recurrent networks to a Transformer
built from scratch, then LoRA fine-tuning and retrieval-augmented generation
(RAG) with Hugging Face. It closes with a benchmark of deep forecasting models
against the classical and feature-based approaches from the earlier projects.

Each project is self-contained:

- a **notebook** for the experiments and write-up
- a **Python module** holding the reusable logic (data loading, features, models,
  training loops, metrics)
- a **`data/`** folder with the dataset it uses
- a **`requirements.txt`** with pinned dependencies

## Projects

| # | Project | Topic | Dataset | Stack |
|---|---------|-------|---------|-------|
| 1 | [Feature-Based Forecasting Pipeline](1feature-based-forecasting-pipeline/) | Leakage-safe feature engineering, temporal CV, direct vs. recursive multi-step forecasting, prediction intervals, model interpretation | UCI Bike Sharing (daily, 2011–2012) | scikit-learn |
| 2 | [Statistical Forecasting Comparison](2statistical-forecasting-comparison/) | Stationarity and ACF/PACF diagnostics, exponential smoothing, ARIMA/SARIMA, structural state-space models, walk-forward backtests | Airline Passengers (monthly, 1949–1960) | statsmodels, SciPy |
| 3 | [Sequential Forecasting Foundations](3sequential-forecasting-foundations/) | Lag/rolling/calendar features, walk-forward validation, naive baselines, metrics by horizon (MAE, RMSE, MAPE, sMAPE, MASE) | Melbourne Daily Min Temperatures (1981–1990) | pandas, scikit-learn |
| 4 | [RNN / LSTM / GRU Sequence Classifier](4rnn-lstm-gru-sequence-classifier/) | From-scratch RNN cell vs. `nn.LSTM` / `nn.GRU`, padding and masking, vanishing gradients, error analysis | UCI Sentiment Labelled Sentences (Amazon, IMDb, Yelp) | PyTorch |
| 5 | [Mini-Transformer Language Model](5mini-transformer-language-model/) | Hand-written multi-head attention, causal and padding masks, positional encoding, decoder-only `MiniGPT`, and an encoder-decoder with cross-attention | Tiny Shakespeare + synthetic sequence reversal | PyTorch |
| 6 | [HF LoRA Fine-Tuning and RAG](6hf-lora-finetuning-and-rag/) | LoRA/PEFT fine-tuning of `distilgpt2`, perplexity evaluation, decoding strategies, dense-retrieval RAG with `flan-t5-small` | *The Adventures of Sherlock Holmes* (Project Gutenberg) | Transformers, PEFT, sentence-transformers |
| 7 | [Deep Forecasting Benchmark](7deep-forecasting-benchmark/) | Seasonal naive and robust STL + AR vs. quantile GBM, LSTM, TCN, N-BEATS, PatchTST and an ensemble. Covers missing-timestamp handling, probabilistic forecasts with interval calibration, metrics by horizon, runtime, error analysis and production recommendations | UCI Bike Sharing (hourly, 2011–2012) | PyTorch, statsmodels, scikit-learn |

## Getting started

Python 3.11+ is recommended. Use a separate virtual environment for each project:

```bash
cd 3sequential-forecasting-foundations
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Then open the project's `.ipynb` file. It imports the helper module next to it, so
run Jupyter from inside the project folder.

### PyTorch projects (4–7)

These notebooks run on CPU and choose the device automatically. For an NVIDIA GPU,
install a CUDA build of PyTorch **before** running `pip install -r requirements.txt`.
Pick the build that matches your driver at <https://pytorch.org/get-started/locally/>,
for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

### Project 6

The first run downloads `distilgpt2`, `google/flan-t5-small` and a
sentence-transformers embedding model from the Hugging Face Hub.

### Project 7

The benchmark trains seven forecasters and takes about 30 minutes end to end on a
laptop CPU, so no GPU is required.

## Datasets

All datasets are small public benchmarks and are included in each project's `data/` folder:

- **Bike Sharing:** Fanaee-T & Gama, UCI Machine Learning Repository
- **Airline Passengers:** Box & Jenkins classic monthly series
- **Daily Minimum Temperatures, Melbourne:** Australian Bureau of Meteorology
- **Sentiment Labelled Sentences:** Kotzias et al., *From Group to Individual Labels using Deep Features*, KDD 2015
- **Tiny Shakespeare:** Andrej Karpathy's `char-rnn` corpus
- **The Adventures of Sherlock Holmes:** Arthur Conan Doyle, public domain via Project Gutenberg
