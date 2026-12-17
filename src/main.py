"""
Main entry point for BCI Motor Control.

Runs the real-time BCI loop: acquire → preprocess → extract → classify → visualize.
"""

import sys
import json
from typing import Optional
from pathlib import Path

import click

from config import get_settings, reset_settings
from src.acquire_data import EEGDataAcquisition
from src.preprocess import EEGPreprocessor
from src.feature_extraction import FeatureExtractor
from src.classify import EEGClassifier
from src.visualize import CursorVisualizer


@click.command()
@click.option("--config", "-c", default="config/config.yaml", help="Path to config file")
@click.option("--headless/--no-headless", default=None, help="Run in headless mode (no display)")
@click.option("--real-hardware/--simulated", default=False, help="Use real OpenBCI hardware")
@click.option("--openbci-port", default=None, help="OpenBCI serial port")
@click.option("--train/--no-train", default=False, help="Train model before running")
@click.option("--health-check", is_flag=True, help="Health check endpoint (returns JSON)")
def main(
    config: str,
    headless: Optional[bool],
    real_hardware: bool,
    openbci_port: Optional[str],
    train: bool,
    health_check: bool,
) -> None:
    """
    Run the BCI Motor Control pipeline.

    Args:
        config: Path to config file
        headless: Run in headless mode (no display)
        real_hardware: Use real OpenBCI hardware instead of simulation
        openbci_port: Serial port for OpenBCI board
        train: Train model before running
        health_check: Health check endpoint (returns JSON status)
    """
    if health_check:
        # Health check for orchestration (Docker, Kubernetes, etc.)
        try:
            reset_settings()
            s = get_settings()
            # Verify critical components
            status = {
                "status": "healthy",
                "version": "0.1.0",
                "config_valid": True,
                "model_dir_exists": s.model_dir.exists(),
                "train_data_dir_exists": s.train_data_dir.exists(),
                "headless_mode": s.headless,
                "random_seed": s.random_seed,
            }
            click.echo(json.dumps(status))
            sys.exit(0)
        except Exception as e:
            click.echo(json.dumps({"status": "unhealthy", "error": str(e)}), err=True)
            sys.exit(1)

    # Load configuration
    reset_settings()
    s = get_settings()

    # Override headless mode if specified
    if headless is not None:
        s.headless = headless

    # Train model if requested
    if train:
        from src.train_classifier import train_model
        train_model()
        return

    # Initialize components
    acquisition = EEGDataAcquisition(
        use_simulated=not real_hardware,
        openbci_port=openbci_port or s.hardware.openbci_port,
    )
    preprocessor = EEGPreprocessor()
    extractor = FeatureExtractor()
    classifier = EEGClassifier()
    visualizer = CursorVisualizer(headless=s.headless)

    # Load classifier model
    try:
        classifier.load_model()
    except FileNotFoundError:
        click.echo(f"Model not found at {classifier.get_model_path()}. Run with --train first.")
        sys.exit(1)

    click.echo("Starting BCI Motor Control loop...")
    click.echo("Press Ctrl+C to stop")

    running = True
    try:
        while running:
            # Acquire EEG data
            raw_data = acquisition.acquire()

            # Preprocess
            preprocessed_data = preprocessor.preprocess(raw_data)

            # Extract features
            features = extractor.extract_features(preprocessed_data)

            # Classify (0: left, 1: right)
            command = classifier.predict(features)

            # Update visualization
            visualizer.update(command)

            # Check for quit event
            running = visualizer.handle_events()

    except KeyboardInterrupt:
        click.echo("\nInterrupted by user")
    finally:
        visualizer.quit()
        click.echo("BCI Motor Control stopped")


if __name__ == "__main__":
    main()
