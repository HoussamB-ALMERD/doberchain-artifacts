# DoberChain: research artifacts

Artifacts that support the manuscript *DoberChain: a blockchain-audited zero-trust gateway for explainable medical IoT security*. This release has the smart contract, the deployment script, the benchmark harness, the synthetic training corpus with its training script, the trained models, and the raw per-trial benchmark data behind every number in the paper's Results section.

## Contents

| Path | What it is |
|---|---|
| `contracts/DoberChainAudit.sol` | The `MedicalIoTAudit` audit-ledger contract (Solidity, compiled with solc 0.8.19, 200 optimizer runs) |
| `scripts/deploy.py` | Compiles the contract with py-solc-x and deploys it to a local Ganache chain (chain ID 1337). Writes the address and ABI to `blockchain/contract_config.json`. |
| `benchmark/benchmark_notary.py` | Benchmark harness: 6 scenarios × 30 trials, seed 42 |
| `data/dober_chain_benchmark.csv` | Raw results, one row per trial (180 rows): input features, model used, threat label, risk score, mitigation tier, ML/mitigation/chain latency, gas used, block number, transaction hash |
| `data/dober_chain_benchmark_summary.json` | Per-scenario summary statistics (n, mean, standard deviation, min, max) computed from the CSV |
| `training/synthetic_training_data.csv` | Synthetic training corpus: 300 flows (200 benign, 50 Mirai-like, 50 Gafgyt-like), generated with seed 42 |
| `training/train_initial_model.py` | Generates the corpus and trains the Random Forest (100 trees, 80/20 stratified split) and the Isolation Forest (contamination 0.1) |
| `models/random_forest.joblib`, `models/isolation_forest.joblib` | The trained models used in the benchmark (scikit-learn 1.8.0) |

## About the data

All data in this repository is **synthetic or generated on a local testbed**:

- The training flows are sampled from per-class feature distributions. They are not captures of real network traffic.
- The benchmark flows are sampled from per-scenario feature distributions.
- IP addresses are simulated testbed addresses (10.0.0.0/24).
- Ethereum addresses and transaction hashes come from a throwaway local Ganache chain.

The repository holds no patient data, no personal data, and no data from any real hospital network.

## Reproducing the results

The harness calls the gateway's production classifier, mitigation and audit handler classes (`flow_extractor.processing.*`). Those classes are part of the gateway codebase and are not included in this release. They are available from the corresponding author on request. With them in place:

```bash
pip install -r requirements.txt
ganache --chain.chainId 1337 &          # Ganache v7.9.2
python scripts/deploy.py                 # deploy MedicalIoTAudit
python benchmark/benchmark_notary.py --trials 30 --seed 42
```

Because the seed is fixed and EVM gas costs are deterministic, risk scores, mitigation tiers and gas costs reproduce exactly. Latencies depend on the host. The paper's figures were measured on an Intel Core i5 with 8 GB RAM running Ubuntu 24.04.

The contract, deployment script, training script, corpus, models and data can all be inspected and reused on their own, without the handler classes.

To regenerate the corpus and retrain the models:

```bash
python training/train_initial_model.py --generate-synthetic
```

## Licence

Code (`contracts/`, `scripts/`, `benchmark/`, `training/*.py`) is under the MIT licence. Data and models (`data/`, `training/*.csv`, `models/`) are under CC BY 4.0. See `LICENSE`.
