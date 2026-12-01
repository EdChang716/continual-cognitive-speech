"""Thin entry point for the isolated seed-31 TRAIN learning diagnostic."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ccspeech.training.learning_diagnostic import main

if __name__ == '__main__':
    main()
