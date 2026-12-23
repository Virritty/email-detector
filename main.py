import argparse
from importlib import import_module
import sys


COMMANDS = {
    'analyze': ('detector.analyzer', 'analyze_file'),
    'batch': ('detector.analyzer', 'analyze_directory'),
    'llm': ('detector.llm', 'analyze_with_llm'),
    'web': ('web.app', 'run_web'),
    'import-data': ('training.data', 'import_datasets'),
    'split-data': ('training.data', 'split_datasets'),
    'train-text': ('training.text', 'train_document'),
    'train-spans': ('training.text', 'train_spans'),
    'train-fusion': ('training.text', 'train_fusion'),
    'check-thresholds': ('training.text', 'check_thresholds'),
    'inspect-ntire': ('detector.image', 'inspect_ntire'),
    'extract-images': ('detector.image', 'extract_features'),
    'train-images': ('training.image', 'train_images'),
    'evaluate-text': ('training.evaluate', 'evaluate_public_text'),
    'compare-mixed': ('training.evaluate', 'compare_mixed'),
    'evaluate-mixed': ('training.evaluate', 'evaluate_mixed'),
    'prepare-fusion': ('training.evaluate', 'prepare_fusion'),
    'evaluate-fusion': ('training.evaluate', 'evaluate_fusion'),
    'build-labeled': ('training.labeled', 'build_labeled'),
    'prepare-labeled': ('training.labeled', 'prepare_labeled'),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Email Detector")
    parser.add_argument("command", choices=COMMANDS)
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.parse_args()
        return
    args = parser.parse_args(sys.argv[1:2])
    module, function = COMMANDS[args.command]
    sys.argv = [f"main.py {args.command}", *sys.argv[2:]]
    getattr(import_module(module), function)()


if __name__ == "__main__":
    main()
