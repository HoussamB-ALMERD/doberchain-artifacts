#!/usr/bin/env python3
"""
DoberChain - MedicalIoTAudit Contract Deployer
===============================================
Compiles DoberChainAudit.sol and deploys the MedicalIoTAudit contract
to a local Ganache Ethereum testnet. Saves the deployed address and full
ABI into blockchain/contract_config.json for use by the DoberMan handlers.

Requirements:
    pip install web3 py-solc-x

Usage:
    # Start Ganache first (in a separate terminal):
    #   ganache --port 8545
    #   OR: npx ganache --port 8545
    #   OR: Open Ganache GUI and set port to 8545

    python blockchain/deploy.py

    # Dry-run (compile only, no deployment):
    python blockchain/deploy.py --compile-only
"""

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Dependency checks — give the engineer actionable pip commands before any
# import error obscures the real cause.
# ---------------------------------------------------------------------------
try:
    from web3 import Web3
    from web3.exceptions import ContractLogicError
except ImportError:
    print("[FATAL] web3 is not installed.")
    print("        Fix: pip install web3")
    sys.exit(1)

try:
    import solcx
    from solcx import (
        compile_standard,
        install_solc,
        get_installed_solc_versions,
    )
except ImportError:
    print("[FATAL] py-solc-x is not installed.")
    print("        Fix: pip install py-solc-x")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration — change these if your environment differs
# ---------------------------------------------------------------------------

GANACHE_URL   = "http://127.0.0.1:8545"
SOLC_VERSION  = "0.8.19"   # Must satisfy the contract's ^0.8.0 pragma

# Paths are resolved relative to THIS file, so the script works regardless
# of the working directory it is called from.
_HERE              = Path(__file__).parent.resolve()
CONTRACT_FILE      = _HERE / "DoberChainAudit.sol"
CONFIG_OUTPUT_FILE = _HERE / "contract_config.json"


# ---------------------------------------------------------------------------
# Step 1 — Ensure the correct solc binary is available
# ---------------------------------------------------------------------------

def ensure_solc(version: str) -> None:
    """
    Check whether solc `version` is already installed via py-solc-x.
    If not, download and install it (requires internet access, ~5 MB).

    Exits the process on failure — there is no point continuing without
    a working compiler.
    """
    print(f"[1/5] Checking for solc {version} ...")

    installed = [str(v) for v in get_installed_solc_versions()]

    if version in installed:
        print(f"      solc {version} is already installed. Skipping download.")
        return

    print(f"      solc {version} not found locally. Downloading ...")
    try:
        install_solc(version, show_progress=True)
        print(f"      solc {version} installed successfully.")
    except Exception as exc:
        print(f"\n[FATAL] Could not install solc {version}: {exc}")
        print("        Check your internet connection, or pre-install solc:")
        print(f"        python -c \"import solcx; solcx.install_solc('{version}')\"")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 2 — Connect to Ganache and validate the environment
# ---------------------------------------------------------------------------

def connect_ganache(url: str) -> Web3:
    """
    Create a Web3 instance connected to Ganache at `url`.

    Performs five validation checks before returning:
      1. HTTP transport can reach the host:port.
      2. The node is responsive (block number check).
      3. At least one account is available for deployment.
      4. The deployer account has a non-zero balance.
      5. Chain ID is printed so the engineer can confirm the right network.

    Exits the process with a clear diagnostic on any failure.
    """
    print(f"\n[2/5] Connecting to Ganache at {url} ...")

    w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 10}))

    # --- Connectivity check ---
    try:
        is_connected = w3.is_connected()
    except AttributeError:
        # web3.py v5 compatibility fallback
        is_connected = w3.isConnected()  # type: ignore[attr-defined]

    if not is_connected:
        print(f"\n[FATAL] Cannot reach Ganache at {url}.")
        print("        Possible fixes:")
        print("          1. Start Ganache:  ganache --port 8545")
        print("          2. Ganache GUI:    RPC Server → http://127.0.0.1:8545")
        print("          3. Check firewall: sudo ufw allow 8545")
        sys.exit(1)

    # --- Node responsiveness ---
    try:
        block_number = w3.eth.block_number
        chain_id     = w3.eth.chain_id
    except Exception as exc:
        print(f"\n[FATAL] Ganache responded to TCP but refused RPC: {exc}")
        print("        The port may be occupied by a different process.")
        sys.exit(1)

    # --- Account availability ---
    accounts = w3.eth.accounts
    if not accounts:
        print("\n[FATAL] Ganache has no unlocked accounts.")
        print("        Start Ganache with: ganache --accounts 10 --port 8545")
        sys.exit(1)

    deployer = accounts[0]

    # --- Balance check ---
    balance_wei = w3.eth.get_balance(deployer)
    balance_eth = w3.from_wei(balance_wei, "ether")

    if balance_wei == 0:
        print(f"\n[FATAL] Deployer account {deployer} has 0 ETH.")
        print("        Ganache accounts should be pre-funded by default.")
        print("        Try: ganache --accounts 10 --defaultBalanceEther 1000")
        sys.exit(1)

    # --- Summary ---
    print(f"      Connected successfully.")
    print(f"      Chain ID         : {chain_id}")
    print(f"      Current block    : {block_number}")
    print(f"      Deployer account : {deployer}")
    print(f"      Deployer balance : {balance_eth:.4f} ETH")

    return w3


# ---------------------------------------------------------------------------
# Step 3 — Compile DoberChainAudit.sol
# ---------------------------------------------------------------------------

def compile_contract(version: str) -> tuple[list, str]:
    """
    Read DoberChainAudit.sol and compile it using the Standard JSON input
    format (mirrors what Hardhat / Foundry use, so output is predictable).

    Returns:
        abi      — list of dicts (the contract's JSON ABI)
        bytecode — hex string of the deployment bytecode (no 0x prefix)

    Exits on:
        - Missing source file
        - Solidity compilation error (syntax, type, etc.)
        - Empty bytecode (abstract contract, pure interface, etc.)
    """
    print(f"\n[3/5] Compiling {CONTRACT_FILE.name} with solc {version} ...")

    if not CONTRACT_FILE.exists():
        print(f"\n[FATAL] Source file not found: {CONTRACT_FILE}")
        print("        Expected layout:  <project_root>/blockchain/DoberChainAudit.sol")
        sys.exit(1)

    source_code = CONTRACT_FILE.read_text(encoding="utf-8")
    filename    = CONTRACT_FILE.name   # "DoberChainAudit.sol"

    standard_json_input = {
        "language": "Solidity",
        "sources": {
            filename: {"content": source_code}
        },
        "settings": {
            "optimizer": {
                "enabled": True,
                "runs": 200,   # Optimise for ~200 external calls (typical audit contract)
            },
            "outputSelection": {
                "*": {
                    "*": [
                        "abi",
                        "evm.bytecode.object",
                        "evm.bytecode.sourceMap",
                        "evm.deployedBytecode.object",
                    ]
                }
            },
        },
    }

    try:
        compiled = compile_standard(standard_json_input, solc_version=version)
    except solcx.exceptions.SolcError as exc:
        print(f"\n[FATAL] Solidity compilation failed:\n")
        # The error message from solcx already contains the compiler's
        # structured diagnostics; print it verbatim.
        print(str(exc))
        sys.exit(1)

    # Navigate the Standard JSON output tree
    try:
        contract_output = compiled["contracts"][filename]["MedicalIoTAudit"]
    except KeyError:
        print(f"\n[FATAL] Contract 'MedicalIoTAudit' not found in compiled output.")
        print("        Confirm the contract name matches exactly (case-sensitive).")
        sys.exit(1)

    abi      = contract_output["abi"]
    bytecode = contract_output["evm"]["bytecode"]["object"]

    if not bytecode:
        print("\n[FATAL] Compiler produced empty bytecode.")
        print("        This happens if MedicalIoTAudit is declared abstract.")
        sys.exit(1)

    # --- Compilation summary ---
    fn_count    = sum(1 for x in abi if x.get("type") == "function")
    event_count = sum(1 for x in abi if x.get("type") == "event")
    byte_size   = len(bytecode) // 2   # hex chars / 2 = bytes

    print(f"      Compilation successful.")
    print(f"      ABI functions  : {fn_count}")
    print(f"      ABI events     : {event_count}")
    print(f"      Bytecode size  : {byte_size} bytes")

    return abi, bytecode


# ---------------------------------------------------------------------------
# Step 4 — Deploy to Ganache
# ---------------------------------------------------------------------------

def deploy_contract(w3: Web3, abi: list, bytecode: str) -> str:
    """
    Deploy MedicalIoTAudit to the connected Ganache instance.

    Uses the first available account (w3.eth.accounts[0]).
    Ganache pre-unlocks all accounts, so no private-key signing is needed.

    Returns:
        contract_address — checksummed hex address of the deployed contract

    Exits on:
        - Gas estimation failure (usually means the constructor would revert)
        - Transaction failure (receipt status != 1)
        - Timeout waiting for receipt (Ganache should mine instantly)
    """
    print(f"\n[4/5] Deploying MedicalIoTAudit ...")

    deployer  = w3.eth.accounts[0]
    Contract  = w3.eth.contract(abi=abi, bytecode=bytecode)

    # --- Gas estimation ---
    # Doing this before transact() gives a clearer error if the constructor
    # would revert (e.g. if deployer doesn't meet a pre-condition).
    try:
        gas_estimate = Contract.constructor().estimate_gas({"from": deployer})
        print(f"      Gas estimate     : {gas_estimate:,}")
    except ContractLogicError as exc:
        print(f"\n[FATAL] Constructor would revert during gas estimation: {exc}")
        sys.exit(1)
    except Exception as exc:
        # Non-revert failure (connection issue, etc.): add a 20% buffer and continue
        print(f"[WARN] Gas estimation failed ({exc}). Using fallback limit.")
        gas_estimate = 3_000_000

    gas_limit = int(gas_estimate * 1.2)   # 20% safety buffer

    # --- Send deployment transaction ---
    try:
        tx_hash = Contract.constructor().transact({
            "from": deployer,
            "gas":  gas_limit,
        })
    except Exception as exc:
        print(f"\n[FATAL] Deployment transaction rejected by Ganache: {exc}")
        print("        Common causes:")
        print("          - Ganache was restarted (accounts reset); re-run deploy.py")
        print("          - Gas limit too low for the contract size")
        sys.exit(1)

    print(f"      Tx hash          : {tx_hash.hex()}")
    print(f"      Waiting for receipt ...")

    # --- Wait for mining (Ganache mines instantly, 30 s is very conservative) ---
    try:
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=30)
    except Exception as exc:
        print(f"\n[FATAL] Timed out waiting for transaction receipt: {exc}")
        print("        Ganache should mine transactions instantly.")
        print(f"        Check Ganache logs for tx {tx_hash.hex()}")
        sys.exit(1)

    # --- Confirm success ---
    if receipt.get("status") != 1:
        print(f"\n[FATAL] Deployment transaction was mined but REVERTED.")
        print(f"        Receipt: {dict(receipt)}")
        sys.exit(1)

    contract_address = receipt["contractAddress"]
    gas_used         = receipt["gasUsed"]
    block_number     = receipt["blockNumber"]

    print(f"      Deployed at block : {block_number}")
    print(f"      Gas used          : {gas_used:,}  (limit was {gas_limit:,})")
    print(f"      Contract address  : {contract_address}")

    return contract_address


# ---------------------------------------------------------------------------
# Step 5 — Persist the contract address and ABI
# ---------------------------------------------------------------------------

def save_config(w3: Web3, contract_address: str, abi: list) -> None:
    """
    Write blockchain/contract_config.json.

    Schema:
        {
          "network":  { url, chain_id, block_deployed },
          "contract": { name, address, deployer, solc_version },
          "abi":      [ ... full ABI array ... ]
        }

    The handlers import this file to instantiate the contract object:
        cfg  = json.load(open("blockchain/contract_config.json"))
        c    = w3.eth.contract(address=cfg["contract"]["address"],
                               abi=cfg["abi"])
    """
    print(f"\n[5/5] Saving deployment config ...")

    config = {
        "network": {
            "name":           "ganache-local",
            "url":            GANACHE_URL,
            "chain_id":       w3.eth.chain_id,
            "block_deployed": w3.eth.block_number,
        },
        "contract": {
            "name":         "MedicalIoTAudit",
            "address":      contract_address,
            "deployer":     w3.eth.accounts[0],
            "solc_version": SOLC_VERSION,
        },
        "abi": abi,
    }

    CONFIG_OUTPUT_FILE.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print(f"      Config saved to : {CONFIG_OUTPUT_FILE}")


# ---------------------------------------------------------------------------
# Post-deployment verification
# ---------------------------------------------------------------------------

def verify_deployment(w3: Web3, contract_address: str, abi: list) -> None:
    """
    Smoke-test the live contract by calling owner() — a pure view call
    that costs no gas and proves the contract is responsive.

    A failure here is logged as a warning (not a fatal exit) because the
    deployment itself succeeded; the issue is likely an ABI mismatch or
    a stale config.
    """
    print(f"\n[*] Verifying live contract ...")

    try:
        contract = w3.eth.contract(
            address=Web3.to_checksum_address(contract_address),
            abi=abi,
        )
        owner           = contract.functions.owner().call()
        total_incidents = contract.functions.totalIncidents().call()

        print(f"      owner()          : {owner}")
        print(f"      totalIncidents() : {total_incidents}  (expected 0 on fresh deploy)")
        print(f"[+] Contract is live and responding correctly.")

    except Exception as exc:
        print(f"[WARN] Verification call failed: {exc}")
        print("       The contract is deployed but the smoke-test read failed.")
        print("       Check that contract_config.json matches the deployed ABI.")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile and deploy MedicalIoTAudit.sol to Ganache",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile the contract and print ABI/bytecode, but do not deploy.",
    )
    parser.add_argument(
        "--ganache-url",
        default=GANACHE_URL,
        help=f"Ganache RPC endpoint (default: {GANACHE_URL})",
    )
    parser.add_argument(
        "--solc-version",
        default=SOLC_VERSION,
        help=f"solc version to use (default: {SOLC_VERSION})",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    print("=" * 62)
    print("  DoberChain — MedicalIoTAudit Contract Deployer")
    print("=" * 62)

    # ---- Step 1: Compiler ------------------------------------------------
    ensure_solc(args.solc_version)

    # ---- Step 2 + 3: Compile ---------------------------------------------
    # compile_contract() is always run so --compile-only can still validate
    # the Solidity source.
    if not args.compile_only:
        w3 = connect_ganache(args.ganache_url)

    abi, bytecode = compile_contract(args.solc_version)

    if args.compile_only:
        print("\n[*] --compile-only flag set. Skipping deployment.")
        print(f"\n    ABI (first 2 entries shown):")
        for entry in abi[:2]:
            print(f"      {json.dumps(entry, indent=6)}")
        print(f"\n    Bytecode (first 128 hex chars): {bytecode[:128]}...")
        print("\n[+] Compile-only run complete. No contract was deployed.")
        return

    # ---- Steps 4 + 5 + Verify --------------------------------------------
    contract_address = deploy_contract(w3, abi, bytecode)
    save_config(w3, contract_address, abi)
    verify_deployment(w3, contract_address, abi)

    # ---- Final summary ---------------------------------------------------
    print("\n" + "=" * 62)
    print("  Deployment complete!")
    print("=" * 62)
    print(f"\n  Contract : {contract_address}")
    print(f"  Config   : {CONFIG_OUTPUT_FILE}")
    print(f"\n  Usage in your handler:")
    print(f"    import json")
    print(f"    from web3 import Web3")
    print(f"    cfg = json.load(open('blockchain/contract_config.json'))")
    print(f"    w3  = Web3(Web3.HTTPProvider(cfg['network']['url']))")
    print(f"    c   = w3.eth.contract(")
    print(f"              address=cfg['contract']['address'],")
    print(f"              abi=cfg['abi'])")
    print(f"    # Log an incident:")
    print(f"    alert_id = Web3.keccak(text='<flow_uid>')")
    print(f"    c.functions.logIncident(")
    print(f"        alert_id, '<flowHash>', 92, 'BLOCKED'")
    print(f"    ).transact({{'from': w3.eth.accounts[0]}})")
    print()


if __name__ == "__main__":
    main()
