#!/usr/bin/env python3
"""
Train Initial ML Models for DoberMan IDS

This script trains two models:
1. Random Forest: Supervised classifier for known threats (Mirai, Gafgyt)
2. Isolation Forest: Unsupervised anomaly detector for zero-days

The trained models are saved as .joblib files for real-time inference.

Usage:
    python train_initial_model.py --train-data flows.csv --output-dir models/

Input CSV Format:
    The CSV should contain flow features extracted by DoberMan with a 'label' column:
    - label: 0=Benign, 1=Mirai, 2=Gafgyt, 3=Other_Malicious
    - Features: duration, orig_bytes, resp_bytes, orig_pkts, resp_pkts,
                mean_iat, std_iat, payload_entropy

Example Dataset Generation:
    1. Capture benign medical device traffic:
       sudo python -m flow_extractor.main -i ens37 -n 10.0.0.0/24 -f csv -o benign.csv

    2. Capture malicious traffic (from Mirai VM or simulation):
       sudo python -m flow_extractor.main -i ens37 -n 10.0.0.0/24 -f csv -o malicious.csv

    3. Combine and label them (add 'label' column manually)

    4. Train models:
       python train_initial_model.py --train-data combined_flows.csv
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib


# Feature sets matching MLClassifierHandler
RF_FEATURES = [
    "duration", "orig_bytes", "resp_bytes",
    "orig_pkts", "resp_pkts", "payload_entropy"
]

IF_FEATURES = [
    "mean_iat", "payload_entropy"
]


def load_and_prepare_data(csv_path: str):
    """
    Load training data from CSV.

    Expected columns:
    - All flow features (from DoberMan output)
    - 'label': 0=Benign, 1=Mirai, 2=Gafgyt, 3=Malicious
    """
    print(f"Loading data from {csv_path}...")

    df = pd.read_csv(csv_path)

    # Check required columns
    required_cols = RF_FEATURES + IF_FEATURES + ['label']
    missing = set(required_cols) - set(df.columns)

    if missing:
        print(f"❌ ERROR: Missing columns in CSV: {missing}")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    # Handle missing/NaN values
    df = df.fillna(0)

    # Remove infinite values
    df = df.replace([np.inf, -np.inf], 0)

    print(f"✓ Loaded {len(df)} flows")
    print(f"  Label distribution:")
    print(df['label'].value_counts().to_dict())

    return df


def train_random_forest(df: pd.DataFrame, output_path: str):
    """
    Train Random Forest for known threat classification.

    Model: Multi-class classifier (Benign vs Mirai vs Gafgyt vs Other)
    Features: duration, orig_bytes, resp_bytes, orig_pkts, resp_pkts, payload_entropy
    """
    print("\n" + "=" * 60)
    print("Training Random Forest (Known Threat Classifier)")
    print("=" * 60)

    # Prepare features and labels
    X = df[RF_FEATURES].values
    y = df['label'].values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Train model
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    # Evaluate
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n✓ Random Forest Trained")
    print(f"  Accuracy: {accuracy * 100:.2f}%")

    # Get unique classes and their names
    unique_classes = sorted(np.unique(y))
    class_names = {0: "Benign", 1: "Mirai", 2: "Gafgyt", 3: "Malicious"}
    target_names = [class_names.get(c, f"Class-{c}") for c in unique_classes]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance
    importances = rf.feature_importances_
    print("\nFeature Importance:")
    for feature, importance in sorted(zip(RF_FEATURES, importances),
                                     key=lambda x: x[1], reverse=True):
        print(f"  {feature:20s}: {importance:.4f}")

    # Save model
    joblib.dump(rf, output_path)
    print(f"\n✓ Model saved to {output_path}")

    return rf


def train_isolation_forest(df: pd.DataFrame, output_path: str):
    """
    Train Isolation Forest for anomaly detection.

    Model: Unsupervised anomaly detector (trained on benign traffic only)
    Features: mean_iat, payload_entropy
    Goal: Detect zero-day threats that deviate from medical device baseline
    """
    print("\n" + "=" * 60)
    print("Training Isolation Forest (Anomaly Detector)")
    print("=" * 60)

    # Use only BENIGN traffic for training (unsupervised)
    benign_df = df[df['label'] == 0]

    if len(benign_df) < 50:
        print("⚠️  WARNING: Insufficient benign samples (<50). IF model may be unreliable.")
        print(f"   Found {len(benign_df)} benign flows. Consider collecting more.")

    X_benign = benign_df[IF_FEATURES].values

    print(f"Training on {len(X_benign)} benign flows (medical device baseline)")

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_benign)

    # Train Isolation Forest
    print("Training Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.1,  # Expect 10% anomalies in general traffic
        random_state=42,
        n_jobs=-1
    )

    iso_forest.fit(X_scaled)

    # Test on benign data (should mostly predict 1 = normal)
    benign_pred = iso_forest.predict(X_scaled)
    normal_rate = (benign_pred == 1).sum() / len(benign_pred)

    print(f"\n✓ Isolation Forest Trained")
    print(f"  Benign recognition rate: {normal_rate * 100:.2f}% (should be ~90%)")

    # Test on malicious data (if available)
    malicious_df = df[df['label'] != 0]
    if len(malicious_df) > 0:
        X_mal = malicious_df[IF_FEATURES].values
        X_mal_scaled = scaler.transform(X_mal)
        mal_pred = iso_forest.predict(X_mal_scaled)
        anomaly_detection_rate = (mal_pred == -1).sum() / len(mal_pred)

        print(f"  Malicious detection rate: {anomaly_detection_rate * 100:.2f}% "
              f"(should be >70%)")

    # Save model + scaler
    models = {
        'model': iso_forest,
        'scaler': scaler
    }
    joblib.dump(models, output_path)
    print(f"\n✓ Model saved to {output_path}")

    return iso_forest, scaler


def generate_synthetic_data(output_path: str = "synthetic_training_data.csv"):
    """
    Generate synthetic training data for testing when real data isn't available.

    Creates realistic flow patterns for:
    - Benign: Medical device traffic (regular, low entropy)
    - Mirai: High packet rate, moderate entropy
    - Gafgyt: High entropy, robotic timing
    """
    print("\n" + "=" * 60)
    print("Generating Synthetic Training Data")
    print("=" * 60)

    np.random.seed(42)

    flows = []

    # === Benign Medical Device Traffic (200 samples) ===
    for _ in range(200):
        flows.append({
            'duration': np.random.uniform(0.5, 30.0),
            'orig_bytes': np.random.randint(50, 5000),
            'resp_bytes': np.random.randint(50, 5000),
            'orig_pkts': np.random.randint(5, 50),
            'resp_pkts': np.random.randint(5, 50),
            'mean_iat': np.random.uniform(0.5, 3.0),  # Human-like timing
            'std_iat': np.random.uniform(0.2, 1.5),    # Variable timing
            'payload_entropy': np.random.uniform(3.5, 6.5),  # Text/compressed
            'label': 0
        })

    # === Mirai Traffic (50 samples) ===
    for _ in range(50):
        flows.append({
            'duration': np.random.uniform(0.1, 5.0),
            'orig_bytes': np.random.randint(100, 20000),  # Large payloads
            'resp_bytes': np.random.randint(0, 100),      # One-way
            'orig_pkts': np.random.randint(50, 500),      # High packet count
            'resp_pkts': np.random.randint(0, 10),
            'mean_iat': np.random.uniform(0.001, 0.05),   # Very fast
            'std_iat': np.random.uniform(0.001, 0.01),    # Regular timing
            'payload_entropy': np.random.uniform(6.0, 7.5),  # Moderate entropy
            'label': 1
        })

    # === Gafgyt Traffic (50 samples) ===
    for _ in range(50):
        flows.append({
            'duration': np.random.uniform(0.5, 10.0),
            'orig_bytes': np.random.randint(500, 10000),
            'resp_bytes': np.random.randint(500, 10000),
            'orig_pkts': np.random.randint(20, 100),
            'resp_pkts': np.random.randint(20, 100),
            'mean_iat': np.random.uniform(0.05, 0.2),     # Robotic
            'std_iat': np.random.uniform(0.001, 0.02),    # Very regular
            'payload_entropy': np.random.uniform(7.5, 8.0),  # High entropy (encrypted)
            'label': 2
        })

    df = pd.DataFrame(flows)
    df.to_csv(output_path, index=False)

    print(f"✓ Generated {len(df)} synthetic flows")
    print(f"  Benign: {(df['label']==0).sum()}")
    print(f"  Mirai: {(df['label']==1).sum()}")
    print(f"  Gafgyt: {(df['label']==2).sum()}")
    print(f"✓ Saved to {output_path}")
    print("\nTo train models with this data:")
    print(f"  python train_initial_model.py --train-data {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Train ML models for DoberMan IDS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--train-data",
        type=str,
        help="Path to training CSV file with 'label' column"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Output directory for trained models (default: models/)"
    )

    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Generate synthetic training data for testing"
    )

    args = parser.parse_args()

    # Generate synthetic data if requested
    if args.generate_synthetic:
        synthetic_path = generate_synthetic_data()
        if not args.train_data:
            args.train_data = synthetic_path

    # Check if training data provided
    if not args.train_data:
        print("ERROR: No training data provided.")
        print("\nOptions:")
        print("  1. Generate synthetic data: --generate-synthetic")
        print("  2. Provide real data: --train-data flows.csv")
        print("\nFor help: python train_initial_model.py --help")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = load_and_prepare_data(args.train_data)

    # Train Random Forest
    rf_path = output_dir / "random_forest.joblib"
    train_random_forest(df, str(rf_path))

    # Train Isolation Forest
    if_path = output_dir / "isolation_forest.joblib"
    train_isolation_forest(df, str(if_path))

    print("\n" + "=" * 60)
    print("🎉 Model Training Complete!")
    print("=" * 60)
    print(f"Models saved to: {output_dir}/")
    print(f"  - {rf_path.name}  (Known threat classifier)")
    print(f"  - {if_path.name}  (Anomaly detector)")
    print("\nTo use these models with DoberMan:")
    print(f"  sudo venv/bin/python -m flow_extractor.main \\")
    print(f"    -i ens37 -n 10.0.0.0/24 \\")
    print(f"    --enable-ml \\")
    print(f"    --rf-model {rf_path} \\")
    print(f"    --if-model {if_path}")


if __name__ == "__main__":
    main()
