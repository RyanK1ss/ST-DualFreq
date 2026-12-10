"""Convenience dispatcher. Run from any directory; child scripts run at repo root."""
import argparse
from pathlib import Path
import subprocess
import sys

COMMANDS = {
    'train-viso': 'train.py',
    'train-satmtb': 'train_mtb.py',
    'infer-viso': 'testSaveMat.py',
    'infer-satmtb': 'test_mtb.py',
    'eval-viso': 'tools/evaluate_viso.py',
    'eval-satmtb': 'eval_mtb_multi.py',
    'eval-satmtb-ap': 'eval_mtb_pr_ap.py',
}

def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Example: python run.py infer-viso --help')
    parser.add_argument('--dry-run', action='store_true', help='print the command without running it')
    parser.add_argument('command', choices=sorted(COMMANDS))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    command = [sys.executable, str(root / COMMANDS[args.command])] + args.arguments
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return 0
    return subprocess.call(command, cwd=str(root))

if __name__ == '__main__':
    sys.exit(main())
