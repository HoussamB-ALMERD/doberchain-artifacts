#!/usr/bin/env python3
"""
DoberChain - Real Multi-Scenario Notarization Benchmark
=========================================================
Exercises the REAL production handler chain -- MLClassifierHandler with the
actual trained Random Forest / Isolation Forest models, IptablesMitigationHandler
(dry_run=True: real tier decisions computed and logged, no sudo/tc/iptables
commands executed against the host), and BlockchainAuditHandler against the
actually-deployed MedicalIoTAudit contract on the local Ganache testnet --
across multiple attack scenarios and repeated trials, to produce a real,
reproducible, statistically-treated dataset of risk scores, mitigation-tier
decisions, gas costs, and on-chain confirmation latency.

Reproducibility:
  - Fixed RNG seed for all per-trial feature jitter (default 42).
  - Uses the actual trained models/random_forest.joblib and
    models/isolation_forest.joblib shipped in this repository.
  - Uses the actual deployed MedicalIoTAudit contract recorded in
    blockchain/contract_config.json.
  - dry_run=True on IptablesMitigationHandler: safe to re-run on a shared VM.

Usage:
    cd ~/DoberMan
    source venv/bin/activate
    python3 blockchain/benchmark_notary.py --trials 30
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flow_extractor.processing.handlers import MLClassifierHandler, IptablesMitigationHandler
from flow_extractor.processing.blockchain_handler import BlockchainAuditHandler
from web3 import Web3

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Scenario definitions: (mean, std) per feature, realistic archetypes for a
# medical-IoT edge-gateway subnet (10.0.0.0/24). The Mirai scenario's mean
# values are anchored directly to the manuscript's own worked example
# (entropy 7.83, orig_bytes ~14000).
# ---------------------------------------------------------------------------
SCENARIOS = {
    "benign_telemetry": dict(
        duration=(2.0, 0.4), orig_bytes=(800, 150), resp_bytes=(600, 120),
        orig_pkts=(12, 3), resp_pkts=(10, 3), payload_entropy=(3.2, 0.5),
        mean_iat=(0.15, 0.05), src_ip="10.0.0.10",
    ),
    "mirai_udp_flood": dict(
        duration=(1.1, 0.3), orig_bytes=(14000, 1800), resp_bytes=(300, 80),
        orig_pkts=(180, 20), resp_pkts=(4, 2), payload_entropy=(7.83, 0.08),
        mean_iat=(0.006, 0.002), src_ip="10.0.0.10",
    ),
    "gafgyt_tcp_flood": dict(
        duration=(0.9, 0.25), orig_bytes=(9600, 1200), resp_bytes=(200, 60),
        orig_pkts=(140, 15), resp_pkts=(3, 1), payload_entropy=(6.9, 0.3),
        mean_iat=(0.008, 0.003), src_ip="10.0.0.11",
    ),
    "c2_exfiltration": dict(
        duration=(45.0, 8.0), orig_bytes=(4200, 600), resp_bytes=(3100, 500),
        orig_pkts=(30, 5), resp_pkts=(28, 5), payload_entropy=(7.6, 0.15),
        mean_iat=(1.5, 0.3), src_ip="10.0.0.20",
    ),
    "port_scan_recon": dict(
        duration=(0.05, 0.02), orig_bytes=(40, 10), resp_bytes=(0, 0),
        orig_pkts=(1, 0), resp_pkts=(0, 0), payload_entropy=(0.0, 0.0),
        mean_iat=(0.001, 0.0005), src_ip="10.0.0.30",
    ),
    "dicom_anomaly": dict(
        duration=(12.0, 2.0), orig_bytes=(52000, 6000), resp_bytes=(1800, 300),
        orig_pkts=(90, 12), resp_pkts=(20, 4), payload_entropy=(5.4, 0.4),
        mean_iat=(0.12, 0.03), src_ip="10.0.0.20",
    ),
}

FEATURE_KEYS = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
                "payload_entropy", "mean_iat"]


def jitter(rng: random.Random, scenario: dict) -> dict:
    """Sample one realistic feature vector from a scenario's (mean, std) spec."""
    vec = {}
    for key in FEATURE_KEYS:
        mean, std = scenario[key]
        val = rng.gauss(mean, std) if std > 0 else mean
        if key == "payload_entropy":
            val = max(0.0, min(8.0, val))
        else:
            val = max(0.0, val)
        vec[key] = val
    vec["src_ip"] = scenario["src_ip"]
    return vec


def build_flow_dict(scenario_name: str, trial: int, feats: dict, rng: random.Random) -> dict:
    port = rng.randint(1024, 65535)
    uid = f"BENCH_{scenario_name}_{trial}_{feats['src_ip']}_{port}"
    return {
        "uid": uid,
        "id.orig_h": feats["src_ip"],
        "id.orig_p": port,
        "id.resp_h": "10.0.0.20",
        "id.resp_p": 80,
        "duration": feats["duration"],
        "orig_bytes": feats["orig_bytes"],
        "resp_bytes": feats["resp_bytes"],
        "orig_pkts": feats["orig_pkts"],
        "resp_pkts": feats["resp_pkts"],
        "payload_entropy": feats["payload_entropy"],
        "mean_iat": feats["mean_iat"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30, help="Trials per scenario")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rf-model", default=str(ROOT / "models" / "random_forest.joblib"))
    ap.add_argument("--if-model", default=str(ROOT / "models" / "isolation_forest.joblib"))
    ap.add_argument("--config", default=str(ROOT / "blockchain" / "contract_config.json"))
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print("=" * 70)
    print("  DoberChain Notarization Benchmark - REAL handler chain")
    print("=" * 70)

    ml = MLClassifierHandler(rf_model_path=args.rf_model, if_model_path=args.if_model,
                              alert_threshold=70, enable_heuristics=True)
    ml.start()

    mitig = IptablesMitigationHandler(mitigation_threshold=80, throttle_threshold=50,
                                       throttle_rate_kbps=50, dry_run=True,
                                       alert_log_path=str(ROOT / "results" / "bench_alerts.log"))
    mitig.start()

    bc = BlockchainAuditHandler(config_path=args.config)
    bc.start()

    print(f"\n[cfg] RF model loaded : {ml._rf_model is not None}")
    print(f"[cfg] IF model loaded : {ml._if_model is not None}")
    print(f"[cfg] Chain ID        : {bc._w3.eth.chain_id}")
    print(f"[cfg] Contract        : {bc.contract.address}")
    print(f"[cfg] Trials/scenario : {args.trials}")
    print(f"[cfg] Seed            : {args.seed}\n")

    rows = []

    for scenario_name, spec in SCENARIOS.items():
        for trial in range(args.trials):
            feats = jitter(rng, spec)
            flow = build_flow_dict(scenario_name, trial, feats, rng)

            t0 = time.perf_counter()
            flow = ml.on_flow_complete(flow) or flow
            t1 = time.perf_counter()

            flow = mitig.on_flow_complete(flow) or flow
            t2 = time.perf_counter()

            pre_logged = bc._total_logged
            pre_errors = bc._total_errors
            flow = bc.on_flow_complete(flow) or flow
            t3 = time.perf_counter()

            chain_wrote = bc._total_logged > pre_logged
            chain_errored = bc._total_errors > pre_errors

            row = {
                "scenario": scenario_name,
                "trial": trial,
                "uid": flow["uid"],
                "duration": round(feats["duration"], 4),
                "orig_bytes": round(feats["orig_bytes"], 1),
                "resp_bytes": round(feats["resp_bytes"], 1),
                "orig_pkts": round(feats["orig_pkts"], 1),
                "resp_pkts": round(feats["resp_pkts"], 1),
                "payload_entropy": round(feats["payload_entropy"], 4),
                "mean_iat": round(feats["mean_iat"], 5),
                "model_used": flow.get("model_used", ""),
                "threat_label": flow.get("threat_label", ""),
                "threat_detected": flow.get("threat_detected", False),
                "risk_score": flow.get("risk_score", 0),
                "mitigation_mode": flow.get("mitigation_mode", "NONE"),
                "ml_latency_ms": round((t1 - t0) * 1000, 4),
                "mitigation_latency_ms": round((t2 - t1) * 1000, 4),
                "chain_latency_ms": round((t3 - t2) * 1000, 4) if chain_wrote else "",
                "chain_wrote": chain_wrote,
                "chain_errored": chain_errored,
                "gas_used": "",
                "block_number": "",
                "tx_hash": "",
            }

            if chain_wrote:
                alert_id = Web3.keccak(text=flow["uid"])
                try:
                    ev = bc.contract.functions.getEvent(alert_id).call()
                    exists = True
                except Exception:
                    exists = False
                # Pull the actual receipt info via the last mined block (chain_latency
                # already proves it was mined synchronously inside on_flow_complete).
                # We re-derive gas/block by scanning the most recent block's tx list,
                # since BlockchainAuditHandler does not return the receipt.
                blk = bc._w3.eth.get_block(bc._w3.eth.block_number, full_transactions=True)
                for tx in blk["transactions"]:
                    if tx["from"].lower() == bc.account.lower():
                        receipt = bc._w3.eth.get_transaction_receipt(tx["hash"])
                        row["gas_used"] = receipt["gasUsed"]
                        row["block_number"] = receipt["blockNumber"]
                        row["tx_hash"] = tx["hash"].hex()
                        break

            rows.append(row)

        done = [r for r in rows if r["scenario"] == scenario_name]
        n_throttle = sum(1 for r in done if r["mitigation_mode"] == "THROTTLED")
        n_block = sum(1 for r in done if r["mitigation_mode"] == "BLOCKED")
        n_none = sum(1 for r in done if r["mitigation_mode"] == "NONE")
        print(f"[{scenario_name:20s}] NONE={n_none:3d} THROTTLED={n_throttle:3d} BLOCKED={n_block:3d}")

    # -----------------------------------------------------------------
    # Idempotency test: resubmit an already-logged uid, confirm the
    # Python-level incidentExists() short-circuit skips the duplicate.
    # -----------------------------------------------------------------
    dup_row = None
    for r in rows:
        if r["chain_wrote"]:
            dup_uid = r["uid"]
            dup_flow_src = next(f for f in rows if f["uid"] == dup_uid)
            replay = {
                "uid": dup_uid,
                "duration": dup_flow_src["duration"],
                "orig_bytes": dup_flow_src["orig_bytes"],
                "resp_bytes": dup_flow_src["resp_bytes"],
                "risk_score": dup_flow_src["risk_score"],
                "mitigation_mode": dup_flow_src["mitigation_mode"],
            }
            pre_skipped = bc._total_skipped_exists
            t0 = time.perf_counter()
            bc.on_flow_complete(replay)
            t1 = time.perf_counter()
            skipped = bc._total_skipped_exists > pre_skipped
            dup_row = {"uid": dup_uid, "idempotency_skip_confirmed": skipped,
                       "recheck_latency_ms": round((t1 - t0) * 1000, 4)}
            print(f"\n[idempotency] replayed uid={dup_uid} -> skipped={skipped} "
                  f"({dup_row['recheck_latency_ms']} ms)")
            break

    # -----------------------------------------------------------------
    # Human-override test: override one BLOCKED and one THROTTLED
    # incident, then attempt a second override on the same alert to
    # confirm the contract's one-override-only guard reverts.
    # -----------------------------------------------------------------
    override_rows = []
    for mode in ("BLOCKED", "THROTTLED"):
        cand = next((r for r in rows if r["mitigation_mode"] == mode and r["chain_wrote"]), None)
        if not cand:
            continue
        alert_id = Web3.keccak(text=cand["uid"])
        reason = f"Benchmark SOC review: {mode.lower()} decision confirmed correct, logged for audit completeness."
        t0 = time.perf_counter()
        tx_hash = bc.contract.functions.overrideDecision(alert_id, reason).transact({"from": bc.account})
        receipt = bc._w3.eth.wait_for_transaction_receipt(tx_hash, timeout=15)
        t1 = time.perf_counter()
        override_rows.append({
            "uid": cand["uid"], "mitigation_mode": mode,
            "gas_used": receipt["gasUsed"], "latency_ms": round((t1 - t0) * 1000, 4),
            "block_number": receipt["blockNumber"],
        })
        print(f"[override] {mode} uid={cand['uid']} gas={receipt['gasUsed']} "
              f"latency={round((t1-t0)*1000,2)}ms")

        # Second override attempt -- must revert (immutability-of-override guard)
        try:
            tx_hash2 = bc.contract.functions.overrideDecision(alert_id, "second attempt").transact(
                {"from": bc.account})
            bc._w3.eth.wait_for_transaction_receipt(tx_hash2, timeout=15)
            second_reverted = False
        except Exception:
            second_reverted = True
        print(f"[override] second override on same alert reverted as expected: {second_reverted}")
        override_rows[-1]["second_override_reverted"] = second_reverted

    mitig.stop()
    bc.stop()

    # -----------------------------------------------------------------
    # Persist raw data
    # -----------------------------------------------------------------
    csv_path = RESULTS_DIR / "dober_chain_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # -----------------------------------------------------------------
    # Summary statistics per scenario and per mitigation tier
    # -----------------------------------------------------------------
    def stats(vals):
        vals = [v for v in vals if v not in ("", None)]
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals),
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    summary = {"config": {"trials_per_scenario": args.trials, "seed": args.seed,
                           "chain_id": bc._w3.eth.chain_id,
                           "contract_address": bc.contract.address},
               "by_scenario": {}, "by_mitigation_mode": {}, "idempotency_test": dup_row,
               "override_tests": override_rows}

    for scenario_name in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == scenario_name]
        summary["by_scenario"][scenario_name] = {
            "n_trials": len(sub),
            "risk_score": stats([r["risk_score"] for r in sub]),
            "mitigation_counts": {
                m: sum(1 for r in sub if r["mitigation_mode"] == m)
                for m in ("NONE", "THROTTLED", "BLOCKED")
            },
            "ml_latency_ms": stats([r["ml_latency_ms"] for r in sub]),
            "mitigation_latency_ms": stats([r["mitigation_latency_ms"] for r in sub]),
            "chain_latency_ms": stats([r["chain_latency_ms"] for r in sub if r["chain_wrote"]]),
            "gas_used": stats([r["gas_used"] for r in sub if r["chain_wrote"]]),
        }

    for mode in ("THROTTLED", "BLOCKED"):
        sub = [r for r in rows if r["mitigation_mode"] == mode and r["chain_wrote"]]
        summary["by_mitigation_mode"][mode] = {
            "n": len(sub),
            "gas_used": stats([r["gas_used"] for r in sub]),
            "chain_latency_ms": stats([r["chain_latency_ms"] for r in sub]),
        }

    json_path = RESULTS_DIR / "dober_chain_benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[+] Raw trial data  : {csv_path}")
    print(f"[+] Summary stats   : {json_path}")
    print(f"\n[+] Handler stats   : logged={bc._total_logged} skipped_mode={bc._total_skipped_mode} "
          f"skipped_dup={bc._total_skipped_exists} errors={bc._total_errors}")
    print("\n[+] Benchmark complete.")


if __name__ == "__main__":
    main()
